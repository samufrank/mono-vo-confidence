#!/usr/bin/env python3
"""
apply_detector.py — Post-processing confidence-aware failure detector for VO pipeline.

Reads metrics.csv files produced by vo_pipeline.py, applies hysteresis-based
failure detection, recomputes trajectories by holding pose on flagged frames,
and evaluates detection quality + system quality.

Parts (flag-based):
  calibrate : compute thresholds from clean-baseline signal distributions
  detect    : apply detector to a single run, recompute trajectory, evaluate
  sweep     : apply detector to all runs in the sweep grid (TODO: after single-run validation)

Usage:
  # Step 1: calibrate thresholds from clean baselines
  python scripts/apply_detector.py --part calibrate --frontend superpoint

  # Step 2: single-run test (Hospital noise 0.18)
  python scripts/apply_detector.py --part detect --frontend superpoint \
    --env hospital_Easy_P000 --corruption gaussian_noise --param noise0.18

  # Step 3: full sweep (after single-run validation)
  python scripts/apply_detector.py --part sweep --frontend superpoint
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESULTS_DIR = Path("results")
CONFIG_DIR = Path("config")

ENVIRONMENTS = [
    "hospital_Easy_P000",
    "neighborhood_Easy_P000",
    "japanesealley_Easy_P001",
    "hospital_Hard_P037",
    "neighborhood_Hard_P000",
    "japanesealley_Hard_P000",
]

# Design-doc recommended starting thresholds
DEFAULTS = dict(
    W=5,                  # causal rolling-mean window for pose_t_dev
    A_t=60.0,             # pose_t_dev entry threshold (degrees)
    B_t=30.0,             # pose_t_dev exit threshold
    N_enter=3,            # consecutive frames to enter DEGRADED
    M_exit=5,             # consecutive frames of all-clear to exit DEGRADED
    MAX_DEGRADED=0,       # force exit after K frames in DEGRADED (0=disabled)
    A_lgfm=0.30,          # lg_frac_matched0 entry (below = bad)
    B_lgfm=0.50,          # lg_frac_matched0 exit (above = ok)
    THRESH_MATCHES=30,    # match count entry threshold
    LG_STOP_THRESH=4,     # lg_stop entry (<=thresh = bad), N=3 consecutive
    LG_STOP_N=3,          # consecutive frames for lg_stop trigger
)


# ---------------------------------------------------------------------------
# Part 1: Threshold calibration
# ---------------------------------------------------------------------------
def calibrate_thresholds(frontend, results_dir, envs):
    """Compute detector thresholds from clean-baseline signal distributions.

    Reads clean metrics.csv from each environment, pools the relevant signals,
    and computes percentile-based thresholds.

    Returns dict of thresholds and saves to config/detector_thresholds_{frontend}.json.
    """
    all_pose_t_dev = []
    all_lgfm = []
    all_matches = []
    all_lg_stop = []

    for env in envs:
        clean_csv = results_dir / env / frontend / "clean" / "metrics.csv"
        if not clean_csv.exists():
            print(f"  [WARN] Clean baseline not found: {clean_csv}")
            continue

        df = pd.read_csv(clean_csv)
        print(f"  {env}: {len(df)} frames")

        # Forward-fill -1 sentinels in pose_t_dev_deg
        ptd = df["pose_t_dev_deg"].replace(-1.0, np.nan).ffill()
        # Apply causal rolling mean (same W as detector will use)
        W = DEFAULTS["W"]
        windowed = ptd.rolling(window=W, min_periods=1).mean()
        valid = windowed.dropna()
        all_pose_t_dev.append(valid.values)

        all_matches.append(df["matches"].values)

        if frontend == "superpoint":
            if "lg_frac_matched0" in df.columns:
                lgfm = df["lg_frac_matched0"].dropna()
                all_lgfm.append(lgfm.values)
            if "lg_stop" in df.columns:
                all_lg_stop.append(df["lg_stop"].dropna().values)

    if not all_pose_t_dev:
        print("[ERROR] No clean baselines found. Cannot calibrate.")
        sys.exit(1)

    pose_t_dev_pool = np.concatenate(all_pose_t_dev)
    matches_pool = np.concatenate(all_matches)
    print(f"\n  Pooled frames: {len(pose_t_dev_pool)} (pose_t_dev), "
          f"{len(matches_pool)} (matches)")

    # --- Trigger 1: percentile-calibrated from clean ---
    # pose_t_dev rises when geometry is ill-conditioned. Percentile calibration
    # sets the boundary at "clearly outside what clean data produces."
    thresholds = dict(DEFAULTS)
    thresholds["A_t"] = float(np.percentile(pose_t_dev_pool, 90))
    thresholds["B_t"] = float(np.percentile(pose_t_dev_pool, 70))

    print(f"\n  Calibrated trigger 1 (pose_t_dev) from clean baselines:")
    print(f"    A_t (90th pct): {thresholds['A_t']:.1f}°")
    print(f"    B_t (70th pct): {thresholds['B_t']:.1f}°")
    print(f"    Clean stats: median={np.median(pose_t_dev_pool):.1f}°, "
          f"mean={np.mean(pose_t_dev_pool):.1f}°, "
          f"max={np.max(pose_t_dev_pool):.1f}°")

    # --- Trigger 2: absolute thresholds (NOT percentile-calibrated) ---
    # Match count and lgfm degrade smoothly with corruption. Percentile
    # calibration from clean would flag all moderately degraded frames,
    # including ok ones. Absolute thresholds target actual failure-level
    # signals (matches < 30, lgfm < 0.30) — well below the operating
    # range even under moderate corruption.
    print(f"\n  Trigger 2 uses fixed absolute thresholds (not calibrated):")
    print(f"    A_lgfm: {thresholds['A_lgfm']:.3f}  (design-doc default)")
    print(f"    B_lgfm: {thresholds['B_lgfm']:.3f}")
    print(f"    THRESH_MATCHES: {thresholds['THRESH_MATCHES']}")

    # Report clean stats for context (not used for calibration)
    print(f"\n  Clean match/lgfm stats (for reference, not used for thresholds):")
    print(f"    matches: median={np.median(matches_pool):.0f}, "
          f"5th pct={np.percentile(matches_pool, 5):.0f}")
    if all_lgfm:
        lgfm_pool = np.concatenate(all_lgfm)
        print(f"    lgfm: median={np.median(lgfm_pool):.3f}, "
              f"10th pct={np.percentile(lgfm_pool, 10):.3f}, "
              f"min={np.min(lgfm_pool):.3f}")

    if all_lg_stop:
        lg_stop_pool = np.concatenate(all_lg_stop)
        print(f"\n  Clean lg_stop stats: "
              f"median={np.median(lg_stop_pool):.0f}, "
              f"min={np.min(lg_stop_pool):.0f}, "
              f"mean={np.mean(lg_stop_pool):.1f}")

    # Save
    CONFIG_DIR.mkdir(exist_ok=True)
    out_path = CONFIG_DIR / f"detector_thresholds_{frontend}.json"
    with open(out_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"\n  Saved thresholds to {out_path}")

    return thresholds


def load_thresholds(frontend):
    """Load calibrated thresholds, fall back to defaults."""
    path = CONFIG_DIR / f"detector_thresholds_{frontend}.json"
    if path.exists():
        with open(path) as f:
            thresholds = json.load(f)
        print(f"  Loaded thresholds from {path}")
        return thresholds
    else:
        print(f"  [WARN] No calibrated thresholds at {path}, using defaults")
        return dict(DEFAULTS)


# ---------------------------------------------------------------------------
# Part 2: Detector logic
# ---------------------------------------------------------------------------
def apply_detector(df, thresholds, approach=1, frontend="superpoint"):
    """Apply hysteresis detector to a metrics DataFrame.

    Approach 1: two-trigger (pose_t_dev + LG matchability + optional lg_stop)
    Approach 2: single-signal (pose_t_dev only) — ablation baseline

    Returns df with added columns:
      windowed_t_dev    : causal rolling-mean of pose_t_dev_deg
      trig1_raw         : per-frame trigger 1 condition (bool)
      trig2_raw         : per-frame trigger 2 condition (bool)
      trig3_raw         : per-frame trigger 3 condition (bool)
      detector_state    : 0=NORMAL, 1=DEGRADED
      trigger_reason    : string describing why detector entered DEGRADED
    """
    n = len(df)
    W = thresholds["W"]
    A_t = thresholds["A_t"]
    B_t = thresholds["B_t"]
    N_enter = thresholds["N_enter"]
    M_exit = thresholds["M_exit"]
    MAX_DEGRADED = thresholds.get("MAX_DEGRADED", 0)
    A_lgfm = thresholds["A_lgfm"]
    B_lgfm = thresholds["B_lgfm"]
    THRESH_MATCHES = thresholds["THRESH_MATCHES"]
    LG_STOP_THRESH = thresholds["LG_STOP_THRESH"]
    LG_STOP_N = thresholds["LG_STOP_N"]

    # --- Signal preparation ---
    # Forward-fill -1 sentinels in pose_t_dev_deg, then apply causal rolling mean
    ptd = df["pose_t_dev_deg"].replace(-1.0, np.nan).ffill()
    windowed_t_dev = ptd.rolling(window=W, min_periods=1).mean()
    df = df.copy()
    df["windowed_t_dev"] = windowed_t_dev

    has_lg = (frontend == "superpoint" and "lg_frac_matched0" in df.columns)
    has_lg_stop = (frontend == "superpoint" and "lg_stop" in df.columns)

    # --- Per-frame trigger conditions ---
    trig1_raw = windowed_t_dev > A_t                 # geometric
    trig1_clear = windowed_t_dev < B_t               # geometric clear

    if approach == 1 and has_lg:
        lgfm = df["lg_frac_matched0"].fillna(0.0)
        trig2_raw = (lgfm < A_lgfm) | (df["matches"] < THRESH_MATCHES)
        # Exit is OR: either signal recovering clears trigger 2.
        # AND-gated exit would trap the detector in DEGRADED whenever
        # lgfm is persistently depressed under sustained corruption,
        # even if match count is adequate for pose estimation.
        trig2_clear = (lgfm > B_lgfm) | (df["matches"] >= THRESH_MATCHES)
    elif approach == 1 and frontend == "sift":
        # SIFT: match count only for trigger 2
        trig2_raw = df["matches"] < THRESH_MATCHES
        trig2_clear = df["matches"] >= THRESH_MATCHES
    else:
        # Approach 2: no trigger 2
        trig2_raw = pd.Series(False, index=df.index)
        trig2_clear = pd.Series(True, index=df.index)

    if approach == 1 and has_lg_stop:
        trig3_raw_frame = df["lg_stop"] <= LG_STOP_THRESH
        trig3_clear = df["lg_stop"] > LG_STOP_THRESH
    else:
        trig3_raw_frame = pd.Series(False, index=df.index)
        trig3_clear = pd.Series(True, index=df.index)

    df["trig1_raw"] = trig1_raw.astype(int)
    df["trig2_raw"] = trig2_raw.astype(int)
    df["trig3_raw"] = trig3_raw_frame.astype(int)

    # --- State machine with hysteresis ---
    detector_state = np.zeros(n, dtype=int)  # 0=NORMAL, 1=DEGRADED
    trigger_reason = [""] * n

    # Counters for consecutive-frame logic
    trig1_consec = 0   # consecutive frames trigger 1 condition holds
    trig3_consec = 0   # consecutive frames trigger 3 condition holds
    clear_consec = 0   # consecutive frames ALL conditions clear (for exit)
    degraded_duration = 0  # frames in current DEGRADED segment
    state = 0          # current state

    for i in range(n):
        # Update trigger 1 consecutive counter
        if trig1_raw.iloc[i]:
            trig1_consec += 1
        else:
            trig1_consec = 0

        # Update trigger 3 consecutive counter
        if trig3_raw_frame.iloc[i]:
            trig3_consec += 1
        else:
            trig3_consec = 0

        # Trigger 1 fires: N consecutive frames above A_t
        t1_fires = trig1_consec >= N_enter

        # Trigger 2 fires: immediate (1-frame-resolved)
        t2_fires = bool(trig2_raw.iloc[i])

        # Trigger 3 fires: LG_STOP_N consecutive frames
        t3_fires = trig3_consec >= LG_STOP_N

        if state == 0:  # NORMAL
            if t1_fires or t2_fires or t3_fires:
                state = 1
                clear_consec = 0
                degraded_duration = 1
                reasons = []
                if t1_fires:
                    reasons.append(f"trig1:windowed_t_dev={windowed_t_dev.iloc[i]:.1f}>{A_t:.0f}")
                if t2_fires:
                    if has_lg:
                        lgfm_val = df["lg_frac_matched0"].iloc[i]
                        reasons.append(f"trig2:lgfm={lgfm_val:.2f}<{A_lgfm:.2f}"
                                       f"|matches={df['matches'].iloc[i]}")
                    else:
                        reasons.append(f"trig2:matches={df['matches'].iloc[i]}<{THRESH_MATCHES}")
                if t3_fires:
                    reasons.append(f"trig3:lg_stop={df['lg_stop'].iloc[i]}")
                trigger_reason[i] = ";".join(reasons)

        elif state == 1:  # DEGRADED
            degraded_duration += 1

            # Duration cap: force exit after MAX_DEGRADED frames
            if MAX_DEGRADED > 0 and degraded_duration >= MAX_DEGRADED:
                state = 0
                degraded_duration = 0
                continue

            # Check if ALL conditions are clear
            all_clear = (
                bool(trig1_clear.iloc[i])
                and bool(trig2_clear.iloc[i])
                and bool(trig3_clear.iloc[i])
            )
            if all_clear:
                clear_consec += 1
            else:
                clear_consec = 0

            if clear_consec >= M_exit:
                state = 0
                degraded_duration = 0

        detector_state[i] = state

    df["detector_state"] = detector_state
    df["trigger_reason"] = trigger_reason

    return df


# ---------------------------------------------------------------------------
# Trajectory I/O and recomputation
# ---------------------------------------------------------------------------
def read_tum(path):
    """Read TUM trajectory file.

    Returns (timestamps, positions[N,3], quaternions[N,4] as xyzw).
    """
    data = np.loadtxt(path)
    timestamps = data[:, 0]
    positions = data[:, 1:4]
    quaternions = data[:, 4:8]  # qx, qy, qz, qw
    return timestamps, positions, quaternions


def poses_to_se3(positions, quaternions):
    """Convert arrays of positions + quaternions (xyzw) to list of 4x4 SE(3) matrices."""
    n = len(positions)
    matrices = np.zeros((n, 4, 4))
    for i in range(n):
        R = Rotation.from_quat(quaternions[i]).as_matrix()  # scipy: xyzw
        matrices[i, :3, :3] = R
        matrices[i, :3, 3] = positions[i]
        matrices[i, 3, 3] = 1.0
    return matrices


def se3_inverse(T):
    """Invert a 4x4 SE(3) matrix."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def se3_to_tum_line(timestamp, T):
    """Convert a 4x4 SE(3) matrix to a TUM format string."""
    t = T[:3, 3]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw
    return f"{int(timestamp)} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def recompute_trajectory(est_path, detector_states, df=None,
                         response="hold", alpha=0.5, cv_decay=0.95,
                         median_window=10, median_k=3.0,
                         alpha_min=0.1, alpha_max=0.9):
    """Dispatch to the appropriate response strategy.

    Args:
        est_path: path to original est.tum
        detector_states: array of 0/1 per metrics row (frame 1..N-1)
        df: metrics DataFrame (needed for selective, adaptive)
        response: one of "hold", "selective", "attenuate", "interpolate",
                  "constvel", "median", "adaptive"
        alpha: attenuation factor for "attenuate" (0=hold, 1=vanilla)
        cv_decay: exponential decay per frame for "constvel"
        median_window: window size for "median" strategy
        median_k: MAD multiplier for outlier detection in "median"
        alpha_min: min alpha for "adaptive" (applied at zero confidence)
        alpha_max: max alpha for "adaptive" (applied at full confidence)

    Returns:
        (timestamps, new_matrices, modified_count)
    """
    timestamps, positions, quaternions = read_tum(est_path)
    n_poses = len(timestamps)
    matrices = poses_to_se3(positions, quaternions)

    # Extract per-frame deltas: delta[i] = inv(T[i-1]) @ T[i]  for i=1..N-1
    deltas = np.zeros((n_poses, 4, 4))
    deltas[0] = np.eye(4)
    for i in range(1, n_poses):
        deltas[i] = se3_inverse(matrices[i - 1]) @ matrices[i]

    n_det = len(detector_states)

    if response == "hold":
        deltas, count = _response_hold(deltas, detector_states, n_poses)
    elif response == "selective":
        deltas, count = _response_selective(deltas, detector_states, df, n_poses)
    elif response == "attenuate":
        deltas, count = _response_attenuate(deltas, detector_states, n_poses, alpha)
    elif response == "adaptive":
        deltas, count = _response_adaptive(deltas, detector_states, df, n_poses,
                                           alpha_min, alpha_max)
    elif response == "trigger_specific":
        deltas, count = _response_trigger_specific(deltas, detector_states, df,
                                                    n_poses, alpha)
    elif response == "interpolate":
        # Interpolation works on absolute poses, not deltas
        new_matrices, count = _response_interpolate(matrices, detector_states, n_poses)
        return timestamps, new_matrices, count
    elif response == "constvel":
        deltas, count = _response_constvel(deltas, detector_states, n_poses, cv_decay)
    elif response == "median":
        deltas, count = _response_median(deltas, detector_states, n_poses,
                                         median_window, median_k)
    else:
        raise ValueError(f"Unknown response strategy: {response}")

    # Reaccumulate from deltas
    new_matrices = np.zeros_like(matrices)
    new_matrices[0] = matrices[0]
    for i in range(1, n_poses):
        new_matrices[i] = new_matrices[i - 1] @ deltas[i]

    return timestamps, new_matrices, count


def _response_hold(deltas, detector_states, n_poses):
    """Strategy: hold — replace all DEGRADED deltas with identity."""
    count = 0
    for j in range(len(detector_states)):
        fi = j + 1
        if fi < n_poses and detector_states[j] == 1:
            deltas[fi] = np.eye(4)
            count += 1
    return deltas, count


def _response_selective(deltas, detector_states, df, n_poses):
    """Strategy A: selective hold — only hold frames that are DEGRADED AND
    have individual-frame evidence of failure (status != ok OR matches < 20).

    Ok frames during DEGRADED keep their estimates.
    """
    count = 0
    if df is None:
        print("  [WARN] selective response needs df, falling back to hold")
        return _response_hold(deltas, detector_states, n_poses)

    statuses = df["status"].values
    matches = df["matches"].values

    for j in range(len(detector_states)):
        fi = j + 1
        if fi < n_poses and detector_states[j] == 1:
            # Only hold if this specific frame looks bad
            if statuses[j] != "ok" or matches[j] < 20:
                deltas[fi] = np.eye(4)
                count += 1
    return deltas, count


def _response_attenuate(deltas, detector_states, n_poses, alpha):
    """Strategy B: attenuate — scale translation component of DEGRADED deltas.

    alpha=0 is hold-pose, alpha=1 is vanilla. Rotation is kept.
    The idea: under degradation, translation magnitude tends to be biased
    upward (noisy matches inflate baseline), but direction is partially
    preserved. Shrinking toward zero reduces drift accumulation.
    """
    count = 0
    for j in range(len(detector_states)):
        fi = j + 1
        if fi < n_poses and detector_states[j] == 1:
            deltas[fi, :3, 3] *= alpha
            count += 1
    return deltas, count


def _response_adaptive(deltas, detector_states, df, n_poses,
                       alpha_min, alpha_max):
    """Strategy F: adaptive α — confidence-proportional gain scheduling.

    Instead of a fixed α for all DEGRADED frames, compute α per-frame from
    confidence signals. High-confidence frames keep more signal, low-confidence
    frames get attenuated harder.

    Mapping: α_i = α_min + (α_max - α_min) * confidence_i
    where confidence_i = inlier_ratio_i (available for both SIFT and SP)

    Special cases:
    - status != ok: force α=0 (full hold, estimate is known-bad)
    - inlier_ratio missing/NaN: use α_min
    - NORMAL frames: untouched

    Controls analogy: gain scheduling — the feedback gain adapts to the
    plant's operating regime based on a measurable scheduling variable.
    """
    count = 0
    if df is None:
        print("  [WARN] adaptive response needs df, falling back to attenuate")
        return _response_attenuate(deltas, detector_states, n_poses,
                                   (alpha_min + alpha_max) / 2)

    statuses = df["status"].values
    inlier_ratios = df["inlier_ratio"].values if "inlier_ratio" in df.columns else None

    # Optional: use lgfm as secondary signal for SP
    has_lgfm = "lg_frac_matched0" in df.columns
    lgfm = df["lg_frac_matched0"].values if has_lgfm else None

    alphas_used = []  # for diagnostics

    for j in range(len(detector_states)):
        fi = j + 1
        if fi >= n_poses:
            break
        if detector_states[j] != 1:
            continue

        # Known failure: full hold
        if statuses[j] != "ok":
            deltas[fi] = np.eye(4)
            alphas_used.append(0.0)
            count += 1
            continue

        # Compute confidence
        if inlier_ratios is not None and not np.isnan(inlier_ratios[j]):
            conf = float(inlier_ratios[j])
        else:
            conf = 0.0

        # Composite: if lgfm available, use geometric mean of inlier_ratio and lgfm
        # This penalizes frames where matcher is uncertain even if inlier ratio
        # happens to be high (few matches can have high inlier ratio by chance)
        if has_lgfm and lgfm is not None and not np.isnan(lgfm[j]):
            conf = np.sqrt(conf * float(lgfm[j]))

        # Map confidence to alpha
        alpha_i = alpha_min + (alpha_max - alpha_min) * np.clip(conf, 0.0, 1.0)

        # Apply: scale translation, keep rotation
        deltas[fi, :3, 3] *= alpha_i
        alphas_used.append(alpha_i)
        count += 1

    # Print summary stats
    if alphas_used:
        arr = np.array(alphas_used)
        print(f"    Adaptive α stats: mean={arr.mean():.3f}, "
              f"median={np.median(arr):.3f}, "
              f"min={arr.min():.3f}, max={arr.max():.3f}, "
              f"pct_held(α=0)={100*(arr==0).mean():.1f}%")

    return deltas, count


def _response_trigger_specific(deltas, detector_states, df, n_poses, alpha):
    """Strategy G: trigger-specific response — different action per failure mode.

    The key insight: trigger 1 (geometric degeneracy) produces estimates where
    the translation DIRECTION is partially usable but magnitude is inflated.
    Trigger 2 (matcher breakdown) produces estimates that are entirely
    unreliable. Applying the same response to both wastes the LG signals.

    Per-frame logic (only during DEGRADED):
    - trig2_raw active on this frame → hold (α=0), estimate is garbage
    - status != ok → hold (α=0), pipeline already failed
    - otherwise (trig1 only) → attenuate (α=alpha), direction is partially good

    This makes the LG contribution visible: Approach 1 should outperform
    Approach 2 specifically in noise regimes where trigger 2 fires.
    """
    count = 0
    if df is None:
        print("  [WARN] trigger_specific needs df, falling back to attenuate")
        return _response_attenuate(deltas, detector_states, n_poses, alpha)

    trig2_raw = df["trig2_raw"].values
    statuses = df["status"].values

    n_hold = 0
    n_attenuate = 0

    for j in range(len(detector_states)):
        fi = j + 1
        if fi >= n_poses:
            break
        if detector_states[j] != 1:
            continue

        if statuses[j] != "ok" or trig2_raw[j] == 1:
            # Matcher breakdown or pipeline failure → full hold
            deltas[fi] = np.eye(4)
            n_hold += 1
        else:
            # Geometric degeneracy only → attenuate
            deltas[fi, :3, 3] *= alpha
            n_attenuate += 1
        count += 1

    print(f"    Trigger-specific: {n_hold} held (trig2/failed), "
          f"{n_attenuate} attenuated (trig1 only)")

    return deltas, count


def _response_interpolate(matrices, detector_states, n_poses):
    """Strategy C: interpolate — LERP positions, SLERP rotations between
    boundary poses of each contiguous DEGRADED segment.

    Non-causal (uses future information). Two-pass:
    1. Find contiguous DEGRADED segments [start, end]
    2. Replace poses within each segment with interpolation between
       matrices[start-1] and matrices[end+1]

    If a segment extends to the start or end of the sequence, use the
    available boundary only (hold from that side).
    """
    new_matrices = matrices.copy()
    count = 0

    # Build segments: list of (first_degraded_pose_idx, last_degraded_pose_idx)
    segments = []
    in_seg = False
    seg_start = None
    for j in range(len(detector_states)):
        fi = j + 1  # pose index
        if fi >= n_poses:
            break
        if detector_states[j] == 1:
            if not in_seg:
                seg_start = fi
                in_seg = True
        else:
            if in_seg:
                segments.append((seg_start, fi - 1))
                in_seg = False
    if in_seg:
        segments.append((seg_start, min(len(detector_states), n_poses - 1)))

    for seg_start, seg_end in segments:
        left_idx = seg_start - 1  # always >= 0 (frame 0 is never DEGRADED)
        right_idx = seg_end + 1

        T_left = new_matrices[left_idx]
        R_left = Rotation.from_matrix(T_left[:3, :3])
        p_left = T_left[:3, 3]

        if right_idx < n_poses:
            T_right = new_matrices[right_idx]
            R_right = Rotation.from_matrix(T_right[:3, :3])
            p_right = T_right[:3, 3]

            seg_len = right_idx - left_idx
            for k in range(seg_start, seg_end + 1):
                t = (k - left_idx) / seg_len  # 0 < t < 1
                # SLERP rotation
                R_interp = Rotation.from_rotvec(
                    (1 - t) * R_left.as_rotvec() + t * R_right.as_rotvec()
                )
                # LERP position
                p_interp = (1 - t) * p_left + t * p_right

                new_matrices[k] = np.eye(4)
                new_matrices[k, :3, :3] = R_interp.as_matrix()
                new_matrices[k, :3, 3] = p_interp
                count += 1
        else:
            # Segment extends to end of sequence — hold from left
            for k in range(seg_start, seg_end + 1):
                new_matrices[k] = T_left.copy()
                count += 1

    return new_matrices, count


def _response_constvel(deltas, detector_states, n_poses, decay):
    """Strategy D: constant-velocity with exponential decay.

    During DEGRADED, replace delta with the last NORMAL delta, decayed
    exponentially each frame. Like open-loop prediction when sensor fails.

    decay=1.0 means pure constant velocity (no decay).
    decay=0.95 means 5% shrinkage per frame.
    """
    count = 0
    last_good_delta = np.eye(4)
    frames_in_degraded = 0

    for j in range(len(detector_states)):
        fi = j + 1
        if fi >= n_poses:
            break

        if detector_states[j] == 0:
            # NORMAL: update last good delta
            last_good_delta = deltas[fi].copy()
            frames_in_degraded = 0
        else:
            # DEGRADED: use decayed version of last good delta
            frames_in_degraded += 1
            d = decay ** frames_in_degraded

            # Decay translation
            predicted = np.eye(4)
            predicted[:3, :3] = last_good_delta[:3, :3]  # keep rotation
            predicted[:3, 3] = last_good_delta[:3, 3] * d  # decay translation

            # Also decay rotation toward identity via SLERP
            R_good = Rotation.from_matrix(last_good_delta[:3, :3])
            R_decayed = Rotation.from_rotvec(R_good.as_rotvec() * d)
            predicted[:3, :3] = R_decayed.as_matrix()

            deltas[fi] = predicted
            count += 1

    return deltas, count


def _response_median(deltas, detector_states, n_poses, window, k):
    """Strategy E: causal median filter on translation deltas.

    Maintains running median of recent translation magnitudes and directions.
    During DEGRADED, any delta whose translation magnitude exceeds
    median + k * MAD is replaced with the median delta.

    Normal deltas are never modified.
    """
    count = 0

    # Collect translation vectors from deltas
    trans = np.array([deltas[i, :3, 3] for i in range(n_poses)])
    mags = np.linalg.norm(trans[1:], axis=1)  # magnitudes for frames 1..N-1

    for j in range(len(detector_states)):
        fi = j + 1
        if fi >= n_poses:
            break

        if detector_states[j] == 0:
            continue  # NORMAL: don't touch

        # Compute stats from recent window (causal: look back only)
        win_start = max(1, fi - window)
        recent_mags = mags[win_start - 1:fi - 1]  # -1 because mags is 0-indexed for frame 1
        if len(recent_mags) < 3:
            continue  # not enough history

        med = np.median(recent_mags)
        mad = np.median(np.abs(recent_mags - med))
        if mad < 1e-8:
            mad = 1e-8  # prevent division by zero

        current_mag = mags[fi - 1]
        if current_mag > med + k * mad:
            # Replace with median-magnitude version of current direction
            direction = trans[fi]
            dir_norm = np.linalg.norm(direction)
            if dir_norm > 1e-10:
                deltas[fi, :3, 3] = direction / dir_norm * med
            else:
                deltas[fi, :3, 3] = np.zeros(3)
            count += 1

    return deltas, count


def write_tum(path, timestamps, matrices):
    """Write trajectory as TUM file."""
    with open(path, "w") as f:
        for i in range(len(timestamps)):
            f.write(se3_to_tum_line(timestamps[i], matrices[i]) + "\n")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def compute_ate_evo(gt_path, est_path):
    """Compute ATE via evo subprocess. Returns dict with mean, rmse, median, std."""
    try:
        result = subprocess.run(
            ["evo_ape", "tum", str(gt_path), str(est_path),
             "-a", "--correct_scale", "-r", "full",
             "--no_warnings", "--plot_mode", "xyz"],
            capture_output=True, text=True, timeout=30
        )
        # Parse evo output
        stats = {}
        for line in result.stdout.split("\n"):
            line = line.strip()
            for key in ["mean", "rmse", "median", "std", "min", "max"]:
                if line.lower().startswith(key):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            stats[key] = float(parts[-1])
                        except ValueError:
                            pass
        if not stats:
            # Try stderr too (evo sometimes prints there)
            for line in result.stderr.split("\n"):
                line = line.strip()
                for key in ["mean", "rmse", "median", "std", "min", "max"]:
                    if line.lower().startswith(key):
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                stats[key] = float(parts[-1])
                            except ValueError:
                                pass
        return stats if stats else None
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"  [WARN] evo_ape failed: {e}")
        return None


def detection_quality(detector_states, actual_status):
    """Compute detection precision, recall, and confusion matrix.

    "Positive" = detector says DEGRADED.
    "True positive" = detector says DEGRADED and frame actually failed.
    """
    is_failed = (actual_status != "ok").astype(int).values
    det = np.array(detector_states)

    tp = int(np.sum((det == 1) & (is_failed == 1)))
    fp = int(np.sum((det == 1) & (is_failed == 0)))
    fn = int(np.sum((det == 0) & (is_failed == 1)))
    tn = int(np.sum((det == 0) & (is_failed == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall,
                total_flagged=tp + fp,
                total_failed=tp + fn,
                total_frames=len(det))


def compute_lead_time(df):
    """For each failure that the detector caught, compute lead time in frames.

    Lead time = how many frames before the failure frame the detector first
    entered DEGRADED state (looking backward from the failure).

    Returns list of (failure_frame, lead_time) tuples. lead_time=0 means
    detector fired on the same frame as failure.
    """
    leads = []
    is_failed = df["status"] != "ok"
    det = df["detector_state"].values

    for i in range(len(df)):
        if is_failed.iloc[i] and det[i] == 1:
            # Walk backward to find when detector first entered DEGRADED
            # in this continuous DEGRADED run
            j = i
            while j > 0 and det[j - 1] == 1:
                j -= 1
            lead = i - j
            leads.append((int(df["frame"].iloc[i]), lead))

    return leads


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def print_diagnostic(df, det_quality, ate_before, ate_after, thresholds,
                     leads, held_count, approach, frontend, response="hold"):
    """Print comprehensive single-run diagnostic."""
    n = len(df)
    n_flagged = int(df["detector_state"].sum())
    n_failed = int((df["status"] != "ok").sum())

    print("\n" + "=" * 72)
    print("DETECTOR DIAGNOSTIC REPORT")
    print("=" * 72)

    # Configuration
    print(f"\n--- Configuration ---")
    print(f"  Frontend: {frontend}")
    print(f"  Approach: {approach}")
    print(f"  Response: {response}")
    max_deg = thresholds.get('MAX_DEGRADED', 0)
    cap_str = f", MAX_DEGRADED={max_deg}" if max_deg > 0 else ""
    print(f"  W={thresholds['W']}, N_enter={thresholds['N_enter']}, "
          f"M_exit={thresholds['M_exit']}{cap_str}")
    print(f"  Trigger 1: windowed_t_dev > {thresholds['A_t']:.1f}° "
          f"(exit < {thresholds['B_t']:.1f}°)")
    if approach == 1:
        print(f"  Trigger 2: lg_frac_matched0 < {thresholds['A_lgfm']:.3f} "
              f"OR matches < {thresholds['THRESH_MATCHES']} "
              f"(exit: lgfm > {thresholds['B_lgfm']:.3f} OR matches >= {thresholds['THRESH_MATCHES']})")
        print(f"  Trigger 3: lg_stop <= {thresholds['LG_STOP_THRESH']} "
              f"for {thresholds['LG_STOP_N']} consecutive frames")

    # Signal statistics on this run
    print(f"\n--- Signal statistics (this run) ---")
    w = df["windowed_t_dev"]
    print(f"  windowed_t_dev: median={w.median():.1f}°, "
          f"mean={w.mean():.1f}°, max={w.max():.1f}°, "
          f"pct>A_t={100 * (w > thresholds['A_t']).mean():.1f}%")
    if "lg_frac_matched0" in df.columns:
        lgfm = df["lg_frac_matched0"]
        print(f"  lg_frac_matched0: median={lgfm.median():.3f}, "
              f"mean={lgfm.mean():.3f}, min={lgfm.min():.3f}, "
              f"pct<A_lgfm={100 * (lgfm < thresholds['A_lgfm']).mean():.1f}%")
    print(f"  matches: median={df['matches'].median():.0f}, "
          f"min={df['matches'].min()}, "
          f"pct<THRESH={100 * (df['matches'] < thresholds['THRESH_MATCHES']).mean():.1f}%")

    # Detection summary
    print(f"\n--- Detection summary ---")
    print(f"  Total frames:      {n}")
    print(f"  Pipeline failures: {n_failed} ({100*n_failed/n:.1f}%)")
    print(f"  Detector flagged:  {n_flagged} ({100*n_flagged/n:.1f}%)")
    print(f"  Frames modified:   {held_count}")

    # Failure type breakdown
    status_counts = df["status"].value_counts()
    print(f"\n  Pipeline failure breakdown:")
    for status, count in status_counts.items():
        if status != "ok":
            flagged_of_type = int(((df["status"] == status) & (df["detector_state"] == 1)).sum())
            print(f"    {status}: {count} total, {flagged_of_type} caught by detector")

    # Confusion matrix
    dq = det_quality
    print(f"\n--- Detection quality ---")
    print(f"                   Actual OK   Actual FAIL")
    print(f"  Det NORMAL:     {dq['tn']:>8}    {dq['fn']:>8}")
    print(f"  Det DEGRADED:   {dq['fp']:>8}    {dq['tp']:>8}")
    print(f"\n  Precision: {dq['precision']:.3f}  (of flagged, frac actually failed)")
    print(f"  Recall:    {dq['recall']:.3f}  (of failed, frac caught)")

    # Lead time
    if leads:
        lead_times = [lt for _, lt in leads]
        print(f"\n--- Lead time (caught failures only) ---")
        print(f"  Mean:   {np.mean(lead_times):.1f} frames")
        print(f"  Median: {np.median(lead_times):.0f} frames")
        print(f"  Max:    {max(lead_times)} frames")
        print(f"  Zero (same frame): {sum(1 for lt in lead_times if lt == 0)} "
              f"of {len(lead_times)}")

    # ATE comparison
    print(f"\n--- System quality (ATE) ---")
    if ate_before:
        print(f"  Before detector:  mean={ate_before.get('mean', '?'):.4f} m, "
              f"rmse={ate_before.get('rmse', '?'):.4f} m")
    else:
        print(f"  Before detector:  (evo failed)")
    if ate_after:
        print(f"  After detector:   mean={ate_after.get('mean', '?'):.4f} m, "
              f"rmse={ate_after.get('rmse', '?'):.4f} m")
    else:
        print(f"  After detector:   (evo failed)")
    if ate_before and ate_after:
        delta_mean = ate_after["mean"] - ate_before["mean"]
        pct = 100 * delta_mean / ate_before["mean"] if ate_before["mean"] > 0 else 0
        direction = "IMPROVED" if delta_mean < 0 else "WORSENED"
        print(f"  Delta:            {delta_mean:+.4f} m ({pct:+.1f}%) — {direction}")

    # Trigger reason summary
    reasons = df.loc[df["trigger_reason"] != "", "trigger_reason"]
    if len(reasons) > 0:
        print(f"\n--- Entry trigger reasons (first 10) ---")
        for _, r in reasons.head(10).items():
            print(f"  {r}")

    # Frame-level trace around failure clusters
    print(f"\n--- Frame trace (failures and detector state) ---")
    print(f"  {'frame':>6} {'status':>20} {'det':>4} {'w_tdev':>8} ", end="")
    if "lg_frac_matched0" in df.columns:
        print(f"{'lgfm':>6} ", end="")
    print(f"{'matches':>8} {'trigger':>6}")

    # Find failure clusters and show context
    is_interesting = (df["status"] != "ok") | (df["detector_state"] == 1)
    shown = set()
    for i in range(n):
        if is_interesting.iloc[i]:
            # Show 3 frames before and after
            for j in range(max(0, i - 3), min(n, i + 4)):
                if j not in shown:
                    shown.add(j)
    # Print in order, limit to 80 lines
    sorted_shown = sorted(shown)
    if len(sorted_shown) > 80:
        sorted_shown = sorted_shown[:80]
        print("  (truncated to first 80 interesting frames)")

    prev_j = -2
    for j in sorted_shown:
        if j > prev_j + 1:
            print(f"  {'...':>6}")
        row = df.iloc[j]
        marker = ""
        if row["status"] != "ok":
            marker += " ←FAIL"
        if row["detector_state"] == 1:
            marker += " ←DET"
        line = (f"  {int(row['frame']):>6} {row['status']:>20} "
                f"{int(row['detector_state']):>4} "
                f"{row['windowed_t_dev']:>8.1f} ")
        if "lg_frac_matched0" in df.columns:
            lgfm_val = row.get("lg_frac_matched0", np.nan)
            line += f"{lgfm_val:>6.3f} " if not np.isnan(lgfm_val) else f"{'nan':>6} "
        line += f"{int(row['matches']):>8} "
        line += f"{marker}"
        print(line)
        prev_j = j

    print("\n" + "=" * 72)


# ---------------------------------------------------------------------------
# Part 2: Detect (single run)
# ---------------------------------------------------------------------------
def run_detect(args, thresholds):
    """Apply detector to a single run, recompute trajectory, evaluate."""
    run_dir = RESULTS_DIR / args.env / args.frontend / args.corruption / args.param
    metrics_csv = run_dir / "metrics.csv"
    est_tum = run_dir / "est.tum"
    gt_tum = RESULTS_DIR / args.env / "gt.tum"

    # Validate paths
    for p, label in [(metrics_csv, "metrics.csv"), (est_tum, "est.tum")]:
        if not p.exists():
            print(f"[ERROR] {label} not found: {p}")
            sys.exit(1)
    if not gt_tum.exists():
        # Try alternative gt.tum location
        alt_gt = run_dir / "gt.tum"
        if alt_gt.exists():
            gt_tum = alt_gt
        else:
            print(f"[WARN] gt.tum not found at {gt_tum} or {alt_gt}")
            gt_tum = None

    print(f"\n--- Loading run: {run_dir} ---")
    df = pd.read_csv(metrics_csv)
    print(f"  Loaded {len(df)} frames from metrics.csv")

    # Apply detector
    print(f"  Applying detector (approach={args.approach}, frontend={args.frontend})...")
    df = apply_detector(df, thresholds, approach=args.approach, frontend=args.frontend)

    # Recompute trajectory
    response = args.response
    print(f"  Recomputing trajectory (response={response})...")
    timestamps, new_matrices, held_count = recompute_trajectory(
        est_tum, df["detector_state"].values, df=df,
        response=response, alpha=args.alpha, cv_decay=args.cv_decay,
        median_window=args.median_window, median_k=args.median_k,
        alpha_min=args.alpha_min, alpha_max=args.alpha_max
    )

    # Write outputs
    out_csv = run_dir / "detector_metrics.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved detector metrics to {out_csv}")

    out_tum = run_dir / "est_detector.tum"
    write_tum(out_tum, timestamps, new_matrices)
    print(f"  Saved detector trajectory to {out_tum}")

    # Evaluate ATE
    ate_before = None
    ate_after = None
    if gt_tum:
        print(f"  Computing ATE (before)...")
        ate_before = compute_ate_evo(gt_tum, est_tum)
        print(f"  Computing ATE (after)...")
        ate_after = compute_ate_evo(gt_tum, out_tum)

    # Detection quality
    dq = detection_quality(df["detector_state"].values, df["status"])
    leads = compute_lead_time(df)

    # Print diagnostic
    print_diagnostic(df, dq, ate_before, ate_after, thresholds,
                     leads, held_count, args.approach, args.frontend,
                     response=args.response)

    return df, dq, ate_before, ate_after


# ---------------------------------------------------------------------------
# Part 3: Sweep (all runs)
# ---------------------------------------------------------------------------
def run_sweep(args, thresholds):
    """Apply detector to all runs in the sweep grid."""
    results = []

    for env in ENVIRONMENTS:
        env_dir = RESULTS_DIR / env / args.frontend
        if not env_dir.exists():
            print(f"  [SKIP] {env_dir} not found")
            continue

        # Find all corruption directories
        for corruption_dir in sorted(env_dir.iterdir()):
            if not corruption_dir.is_dir():
                continue
            corruption = corruption_dir.name
            if corruption.startswith("clean"):
                continue  # skip clean baselines

            # Find all param subdirectories
            for param_dir in sorted(corruption_dir.iterdir()):
                if not param_dir.is_dir():
                    continue
                param = param_dir.name
                metrics_csv = param_dir / "metrics.csv"
                est_tum = param_dir / "est.tum"

                if not metrics_csv.exists() or not est_tum.exists():
                    continue

                gt_tum = RESULTS_DIR / env / "gt.tum"

                print(f"\n  Processing: {env}/{corruption}/{param}")
                df = pd.read_csv(metrics_csv)
                df = apply_detector(df, thresholds, approach=args.approach,
                                    frontend=args.frontend)

                timestamps, new_matrices, held_count = recompute_trajectory(
                    est_tum, df["detector_state"].values, df=df,
                    response=args.response, alpha=args.alpha,
                    cv_decay=args.cv_decay,
                    median_window=args.median_window,
                    median_k=args.median_k,
                    alpha_min=args.alpha_min,
                    alpha_max=args.alpha_max
                )

                # Save outputs
                df.to_csv(param_dir / "detector_metrics.csv", index=False)
                out_tum = param_dir / "est_detector.tum"
                write_tum(out_tum, timestamps, new_matrices)

                # Evaluate
                ate_before = compute_ate_evo(gt_tum, est_tum) if gt_tum.exists() else None
                ate_after = compute_ate_evo(gt_tum, out_tum) if gt_tum.exists() else None
                dq = detection_quality(df["detector_state"].values, df["status"])

                n = len(df)
                row = dict(
                    env=env, corruption=corruption, param=param,
                    response=args.response,
                    n_frames=n,
                    n_failed=int((df["status"] != "ok").sum()),
                    n_flagged=int(df["detector_state"].sum()),
                    held=held_count,
                    precision=dq["precision"],
                    recall=dq["recall"],
                    tp=dq["tp"], fp=dq["fp"], fn=dq["fn"], tn=dq["tn"],
                )
                if ate_before:
                    row["ate_before_mean"] = ate_before.get("mean")
                    row["ate_before_rmse"] = ate_before.get("rmse")
                if ate_after:
                    row["ate_after_mean"] = ate_after.get("mean")
                    row["ate_after_rmse"] = ate_after.get("rmse")
                if ate_before and ate_after:
                    row["ate_delta_mean"] = ate_after["mean"] - ate_before["mean"]
                    row["ate_pct_change"] = (
                        100 * (ate_after["mean"] - ate_before["mean"]) / ate_before["mean"]
                        if ate_before["mean"] > 0 else 0
                    )

                results.append(row)
                ate_b = row.get('ate_before_mean')
                ate_a = row.get('ate_after_mean')
                ate_b_str = f"{ate_b:.3f}" if isinstance(ate_b, (int, float)) else "?"
                ate_a_str = f"{ate_a:.3f}" if isinstance(ate_a, (int, float)) else "?"
                print(f"    flagged={row['n_flagged']}/{n}, "
                      f"prec={dq['precision']:.2f}, rec={dq['recall']:.2f}, "
                      f"ATE: {ate_b_str} → {ate_a_str}")

    # Save sweep summary
    if results:
        sweep_df = pd.DataFrame(results)
        # Build descriptive directory name including response-specific params
        sweep_name = f"detector_sweep_{args.frontend}_approach{args.approach}_{args.response}"
        if args.response == "attenuate":
            sweep_name += f"_a{args.alpha}"
        elif args.response == "adaptive":
            sweep_name += f"_amin{args.alpha_min}_amax{args.alpha_max}"
        elif args.response == "constvel":
            sweep_name += f"_decay{args.cv_decay}"
        max_deg = thresholds.get("MAX_DEGRADED", 0)
        if max_deg > 0:
            sweep_name += f"_cap{max_deg}"
        out_dir = Path("analysis") / sweep_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "sweep_summary.csv"
        sweep_df.to_csv(out_csv, index=False)
        print(f"\n  Saved sweep summary ({len(results)} runs) to {out_csv}")

        # Quick summary
        print(f"\n--- Sweep summary ---")
        print(f"  Runs processed: {len(results)}")
        if "ate_delta_mean" in sweep_df.columns:
            improved = (sweep_df["ate_delta_mean"] < 0).sum()
            worsened = (sweep_df["ate_delta_mean"] > 0).sum()
            print(f"  ATE improved: {improved}, worsened: {worsened}")
            print(f"  Mean ATE delta: {sweep_df['ate_delta_mean'].mean():+.4f} m")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Confidence-aware failure detector for VO pipeline (post-processing)")
    parser.add_argument("--part", required=True,
                        choices=["calibrate", "detect", "sweep"],
                        help="Which part to run")
    parser.add_argument("--frontend", default="superpoint",
                        choices=["sift", "superpoint"])
    parser.add_argument("--approach", type=int, default=1, choices=[1, 2],
                        help="1=two-trigger, 2=single-signal ablation")
    parser.add_argument("--env", type=str, default=None,
                        help="Environment name (for detect mode)")
    parser.add_argument("--corruption", type=str, default=None,
                        help="Corruption type (for detect mode)")
    parser.add_argument("--param", type=str, default=None,
                        help="Param subdirectory name (for detect mode)")

    # Threshold overrides
    parser.add_argument("--A_t", type=float, default=None)
    parser.add_argument("--B_t", type=float, default=None)
    parser.add_argument("--A_lgfm", type=float, default=None)
    parser.add_argument("--B_lgfm", type=float, default=None)
    parser.add_argument("--thresh_matches", type=int, default=None)
    parser.add_argument("--W", type=int, default=None)
    parser.add_argument("--N_enter", type=int, default=None)
    parser.add_argument("--M_exit", type=int, default=None)
    parser.add_argument("--lg_stop_thresh", type=int, default=None,
                        help="lg_stop entry threshold (<=thresh = bad). Set to 0 to disable trigger 3.")
    parser.add_argument("--lg_stop_n", type=int, default=None)
    parser.add_argument("--max_degraded", type=int, default=None,
                        help="Force exit DEGRADED after K frames (0=disabled)")

    # Response strategy
    parser.add_argument("--response", default="hold",
                        choices=["hold", "selective", "attenuate",
                                 "interpolate", "constvel", "median",
                                 "adaptive", "trigger_specific"],
                        help="Response strategy for DEGRADED frames")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Attenuation factor for 'attenuate' (0=hold, 1=vanilla)")
    parser.add_argument("--alpha_min", type=float, default=0.1,
                        help="Min alpha for 'adaptive' (at zero confidence)")
    parser.add_argument("--alpha_max", type=float, default=0.9,
                        help="Max alpha for 'adaptive' (at full confidence)")
    parser.add_argument("--cv_decay", type=float, default=0.95,
                        help="Exponential decay per frame for 'constvel'")
    parser.add_argument("--median_window", type=int, default=10,
                        help="Window size for 'median' filter")
    parser.add_argument("--median_k", type=float, default=3.0,
                        help="MAD multiplier for 'median' outlier detection")

    args = parser.parse_args()

    print(f"apply_detector.py — part={args.part}, frontend={args.frontend}, "
          f"approach={args.approach}")

    if args.part == "calibrate":
        thresholds = calibrate_thresholds(args.frontend, RESULTS_DIR, ENVIRONMENTS)

    elif args.part == "detect":
        if not all([args.env, args.corruption, args.param]):
            parser.error("--env, --corruption, --param required for detect mode")
        thresholds = load_thresholds(args.frontend)
        # Apply any overrides
        for key in ["A_t", "B_t", "A_lgfm", "B_lgfm", "W", "N_enter", "M_exit"]:
            val = getattr(args, key, None)
            if val is not None:
                thresholds[key] = val
                print(f"  Override: {key}={val}")
        if args.thresh_matches is not None:
            thresholds["THRESH_MATCHES"] = args.thresh_matches
            print(f"  Override: THRESH_MATCHES={args.thresh_matches}")
        if args.lg_stop_thresh is not None:
            thresholds["LG_STOP_THRESH"] = args.lg_stop_thresh
            print(f"  Override: LG_STOP_THRESH={args.lg_stop_thresh}")
        if args.lg_stop_n is not None:
            thresholds["LG_STOP_N"] = args.lg_stop_n
            print(f"  Override: LG_STOP_N={args.lg_stop_n}")
        if args.max_degraded is not None:
            thresholds["MAX_DEGRADED"] = args.max_degraded
            print(f"  Override: MAX_DEGRADED={args.max_degraded}")

        run_detect(args, thresholds)

    elif args.part == "sweep":
        thresholds = load_thresholds(args.frontend)
        for key in ["A_t", "B_t", "A_lgfm", "B_lgfm", "W", "N_enter", "M_exit"]:
            val = getattr(args, key, None)
            if val is not None:
                thresholds[key] = val
        if args.thresh_matches is not None:
            thresholds["THRESH_MATCHES"] = args.thresh_matches
        if args.lg_stop_thresh is not None:
            thresholds["LG_STOP_THRESH"] = args.lg_stop_thresh
        if args.lg_stop_n is not None:
            thresholds["LG_STOP_N"] = args.lg_stop_n
        if args.max_degraded is not None:
            thresholds["MAX_DEGRADED"] = args.max_degraded

        run_sweep(args, thresholds)


if __name__ == "__main__":
    main()
