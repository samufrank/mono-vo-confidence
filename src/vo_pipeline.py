#!/usr/bin/env python3
"""
Monocular VO pipeline using SIFT + BFMatcher on TartanAir.
Week 1: Validate clean-data trajectory before adding degradation.

Usage:
    python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000

    # Quick test on 50 frames:
    python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 --max-frames 50

Outputs (all in results/):
    est_{tag}.tum          - Estimated trajectory (TUM format)
    gt_{tag}.tum           - Ground truth trajectory (TUM format)
    metrics_{tag}.csv      - Per-frame matching stats + APE + RPE
    summary_{tag}.json     - Run parameters + APE/RPE summary statistics

Author: Sam Ehrle
Course: EEE515 Spring 2026, ASU
"""

import argparse
import csv
import cv2
import json
import numpy as np
import time
from pathlib import Path
from scipy.spatial.transform import Rotation

# Deterministic RANSAC — same results every run
cv2.setRNGSeed(42)


# === TartanAir Intrinsics (640x480, fixed across all sequences) ===
K = np.array([
    [320.0,   0.0, 320.0],
    [  0.0, 320.0, 240.0],
    [  0.0,   0.0,   1.0]
])
FOCAL = 320.0
PP = (320.0, 240.0)


# === I/O Utilities ===

def get_sequence_dir(data_root, env, difficulty, seq):
    """Find the actual sequence directory, handling TartanAir layout variants."""
    # Single nesting: env/difficulty/seq/
    p1 = Path(data_root) / env / difficulty / seq
    if p1.exists():
        return p1
    # Double nesting: env/env/difficulty/seq/
    p2 = Path(data_root) / env / env / difficulty / seq
    if p2.exists():
        return p2
    raise FileNotFoundError(
        f"Sequence not found at {p1} or {p2}.\n"
        f"  Check --data-root, --env, --difficulty, --seq"
    )


def load_tartanair_gt(pose_file):
    """Load TartanAir ground truth poses.

    Each line: tx ty tz qx qy qz qw
    These are camera-to-world transforms (position + orientation in NED world frame).
    Returns list of 4x4 numpy arrays.
    """
    poses = []
    with open(pose_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 7:
                continue
            tx, ty, tz, qx, qy, qz, qw = map(float, parts)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = [tx, ty, tz]
            poses.append(T)
    return poses


def poses_to_tum(poses, output_file):
    """Write 4x4 camera-to-world poses in TUM format.

    TUM format: timestamp tx ty tz qx qy qz qw
    Uses frame index as timestamp (TartanAir has no real timestamps).
    """
    with open(output_file, 'w') as f:
        for i, T in enumerate(poses):
            t = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()  # scipy: [qx, qy, qz, qw]
            f.write(f"{i} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def save_metrics(metrics, output_file):
    """Write per-frame metrics to CSV for later analysis."""
    if not metrics:
        return
    fieldnames = metrics[0].keys()
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


# === Evaluation ===

def evaluate_trajectory(gt_tum_file, est_tum_file):
    """Compute APE and RPE using evo's Python API with Sim(3) alignment.

    Returns:
        ape_stats: dict with mean, median, rmse, std, min, max, sse
        rpe_stats: dict with mean, median, rmse, std, min, max, sse
        per_frame: list of dicts with frame, ape, rpe per frame
    """
    import copy
    from evo.core import metrics as evo_metrics
    from evo.core import sync
    from evo.core.metrics import PoseRelation, Unit
    from evo.tools import file_interface

    traj_ref = file_interface.read_tum_trajectory_file(str(gt_tum_file))
    traj_est = file_interface.read_tum_trajectory_file(str(est_tum_file))

    # Associate by timestamp (frame index)
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

    # Sim(3) alignment: correct scale + SE(3) alignment
    traj_est_aligned = copy.deepcopy(traj_est)
    traj_est_aligned.align(traj_ref, correct_scale=True)

    # --- APE ---
    ape_metric = evo_metrics.APE(PoseRelation.translation_part)
    ape_metric.process_data((traj_ref, traj_est_aligned))
    ape_stats = ape_metric.get_all_statistics()
    ape_errors = ape_metric.error  # per-frame array

    # --- RPE frame-to-frame (delta=1) — for per-frame failure correlation ---
    rpe_metric = evo_metrics.RPE(
        PoseRelation.translation_part,
        delta=1,
        delta_unit=Unit.frames,
        all_pairs=False
    )
    rpe_metric.process_data((traj_ref, traj_est_aligned))
    rpe_stats = rpe_metric.get_all_statistics()
    rpe_errors = rpe_metric.error  # per-pair array (n-1 entries)

    # --- RPE 200-frame window — TartanAir paper's drift convention (meters) ---
    # TartanAir paper reports per-200-frame translational drift; converting to
    # cm/s requires a frame-rate assumption (paper uses ~10 Hz for Hospital).
    # We store in meters here and let paper-writing decide the unit conversion.
    rpe200_stats = None
    try:
        rpe200_metric = evo_metrics.RPE(
            PoseRelation.translation_part,
            delta=200,
            delta_unit=Unit.frames,
            all_pairs=False
        )
        rpe200_metric.process_data((traj_ref, traj_est_aligned))
        rpe200_stats = rpe200_metric.get_all_statistics()
    except Exception as e:
        # Short sequences (<200 frames) can't support this metric
        print(f"  RPE-200 skipped: {e}")

    # Build per-frame data
    # APE has n entries (one per frame), RPE has n-1 (one per consecutive pair)
    per_frame = []
    for i in range(len(ape_errors)):
        entry = {
            'frame': i,
            'ape': float(ape_errors[i]),
            'rpe': float(rpe_errors[i]) if i < len(rpe_errors) else None,
        }
        per_frame.append(entry)

    rpe200_dict = dict(rpe200_stats) if rpe200_stats is not None else None
    return dict(ape_stats), dict(rpe_stats), rpe200_dict, per_frame


# === VO Pipeline ===

def run_vo(image_dir, max_frames=None, lowe_ratio=0.75, ransac_thresh=1.0,
           nfeatures=2000):
    """Run monocular SIFT VO on sequential images.

    Args:
        image_dir: Path to directory of left images (*.png)
        max_frames: Process at most this many frames (None = all)
        lowe_ratio: Lowe's ratio test threshold
        ransac_thresh: RANSAC inlier threshold in pixels
        nfeatures: Max SIFT features per frame

    Returns:
        estimated_poses: list of 4x4 camera-to-world matrices
        metrics: list of per-frame metric dicts
    """
    # Sorted image paths
    images = sorted(image_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No .png images found in {image_dir}")
    if max_frames is not None:
        images = images[:max_frames]
    n = len(images)
    print(f"Processing {n} frames from {image_dir}")
    print(f"  SIFT nfeatures={nfeatures}, Lowe ratio={lowe_ratio}, "
          f"RANSAC thresh={ransac_thresh}px")

    # Detector + matcher
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    # State
    T_wc = np.eye(4)  # camera-to-world, frame 0 at origin
    estimated_poses = [T_wc.copy()]
    metrics = []

    # First frame
    prev_img = cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE)
    if prev_img is None:
        raise IOError(f"Failed to read {images[0]}")
    prev_kp, prev_desc = sift.detectAndCompute(prev_img, None)

    for i in range(1, n):
        t_frame_start = time.perf_counter()
        curr_img = cv2.imread(str(images[i]), cv2.IMREAD_GRAYSCALE)
        if curr_img is None:
            print(f"  Frame {i}: failed to read image, skipping")
            estimated_poses.append(T_wc.copy())
            continue
        curr_kp, curr_desc = sift.detectAndCompute(curr_img, None)

        m = {
            'frame': i,
            'kp_prev': len(prev_kp),
            'kp_curr': len(curr_kp),
            'matches': 0,
            'inliers': 0,
            'inlier_ratio': 0.0,
            'status': 'pending',
            'time_ms': 0.0,  # filled at end of iteration
        }

        # --- Matching with Lowe's ratio test ---
        good = []
        if (prev_desc is not None and curr_desc is not None
                and len(prev_desc) >= 2 and len(curr_desc) >= 2):
            raw_matches = bf.knnMatch(prev_desc, curr_desc, k=2)
            good = [a for a, b in raw_matches if a.distance < lowe_ratio * b.distance]
        m['matches'] = len(good)

        if len(good) < 8:
            print(f"  Frame {i}: only {len(good)} matches — holding pose")
            m['status'] = 'insufficient_matches'
            m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
            metrics.append(m)
            estimated_poses.append(T_wc.copy())
            prev_kp, prev_desc = curr_kp, curr_desc
            continue

        # Extract matched point coords
        pts_prev = np.float32([prev_kp[g.queryIdx].pt for g in good])
        pts_curr = np.float32([curr_kp[g.trainIdx].pt for g in good])

        # --- Essential matrix via RANSAC ---
        E, mask_E = cv2.findEssentialMat(
            pts_prev, pts_curr,
            focal=FOCAL, pp=PP,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=ransac_thresh
        )

        if E is None or mask_E is None:
            print(f"  Frame {i}: findEssentialMat failed — holding pose")
            m['status'] = 'E_failed'
            m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
            metrics.append(m)
            estimated_poses.append(T_wc.copy())
            prev_kp, prev_desc = curr_kp, curr_desc
            continue

        inliers = int(mask_E.sum())
        m['inliers'] = inliers
        m['inlier_ratio'] = inliers / len(good) if len(good) > 0 else 0.0

        # --- Recover R, t ---
        n_pose_inliers, R, t, mask_pose = cv2.recoverPose(
            E, pts_prev, pts_curr,
            focal=FOCAL, pp=PP,
            mask=mask_E.copy()
        )

        if n_pose_inliers < 10:
            print(f"  Frame {i}: recoverPose chirality check left "
                  f"{n_pose_inliers} pts — holding pose")
            m['status'] = 'chirality_fail'
            m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
            metrics.append(m)
            estimated_poses.append(T_wc.copy())
            prev_kp, prev_desc = curr_kp, curr_desc
            continue

        # --- Accumulate pose ---
        T_rel_inv = np.eye(4)
        T_rel_inv[:3, :3] = R.T
        T_rel_inv[:3, 3] = (-R.T @ t).flatten()

        T_wc = T_wc @ T_rel_inv

        m['status'] = 'ok'
        m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
        metrics.append(m)
        estimated_poses.append(T_wc.copy())

        # Progress
        if i % 50 == 0 or i == n - 1:
            pos = T_wc[:3, 3]
            print(f"  Frame {i:>4d}/{n-1}: {len(good):>4d} matches, "
                  f"{inliers:>4d} inliers ({m['inlier_ratio']*100:4.0f}%), "
                  f"pos=[{pos[0]:7.2f}, {pos[1]:7.2f}, {pos[2]:7.2f}]")

        prev_kp, prev_desc = curr_kp, curr_desc

    return estimated_poses, metrics


# === Main ===

def main():
    parser = argparse.ArgumentParser(
        description="Monocular VO (SIFT) on TartanAir sequences",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data-root", default="data/tartanair",
                        help="Root of TartanAir dataset")
    parser.add_argument("--env", default="hospital",
                        help="TartanAir environment name")
    parser.add_argument("--difficulty", default="Easy",
                        choices=["Easy", "Hard"],
                        help="Trajectory difficulty (camera motion aggressiveness)")
    parser.add_argument("--seq", default="P000",
                        help="Sequence ID (e.g., P000, P001)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Limit number of frames (for quick testing)")
    parser.add_argument("--results-dir", default="results",
                        help="Output directory for trajectories and metrics")
    parser.add_argument("--nfeatures", type=int, default=2000,
                        help="Max SIFT features per frame")
    parser.add_argument("--lowe-ratio", type=float, default=0.75,
                        help="Lowe's ratio test threshold")
    parser.add_argument("--ransac-thresh", type=float, default=1.0,
                        help="RANSAC inlier threshold (pixels)")
    args = parser.parse_args()

    # Paths
    try:
        seq_dir = get_sequence_dir(args.data_root, args.env, args.difficulty, args.seq)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    image_dir = seq_dir / "image_left"
    pose_file = seq_dir / "pose_left.txt"

    if not image_dir.exists():
        print(f"ERROR: Image directory not found: {image_dir}")
        return 1
    if not pose_file.exists():
        print(f"ERROR: Pose file not found: {pose_file}")
        return 1

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Tag auto-derivation: sequence ID + any knob that deviates from default.
    # Extend this dict when new flags are added (e.g. degradation wrapper).
    # Keeping defaults silent means clean runs hit predictable canonical paths,
    # while sweeps get self-documenting filenames.
    DEFAULTS = {
        'nfeatures': 2000,
        'lowe_ratio': 0.75,
        'ransac_thresh': 1.0,
    }
    SHORT_NAMES = {
        'nfeatures': 'nf',
        'lowe_ratio': 'lr',
        'ransac_thresh': 'rt',
    }
    tag_parts = [args.env, args.difficulty, args.seq]
    for knob, default_val in DEFAULTS.items():
        actual = getattr(args, knob)
        if actual != default_val:
            tag_parts.append(f"{SHORT_NAMES[knob]}{actual}")
    tag = "_".join(tag_parts)
    print(f"Run tag: {tag}")

    # --- Load and convert ground truth ---
    print(f"\nLoading ground truth from {pose_file}")
    gt_poses = load_tartanair_gt(pose_file)
    gt_tum_file = results_dir / f"gt_{tag}.tum"
    poses_to_tum(gt_poses, gt_tum_file)
    print(f"  {len(gt_poses)} GT poses -> {gt_tum_file}")

    # --- Run VO ---
    print(f"\nRunning SIFT VO on {tag}...")
    est_poses, metrics = run_vo(
        image_dir,
        max_frames=args.max_frames,
        lowe_ratio=args.lowe_ratio,
        ransac_thresh=args.ransac_thresh,
        nfeatures=args.nfeatures,
    )

    # Truncate GT if needed (--max-frames)
    if len(gt_poses) > len(est_poses):
        gt_poses = gt_poses[:len(est_poses)]
        poses_to_tum(gt_poses, gt_tum_file)

    # --- Save a sample frame for visual sanity check / paper figures ---
    # Once degradation is added, this captures what the pipeline *actually saw*,
    # which is invaluable for post-hoc debugging and figure assembly.
    try:
        images_sorted = sorted(image_dir.glob("*.png"))
        if args.max_frames is not None:
            images_sorted = images_sorted[:args.max_frames]
        sample_idx = min(100, len(images_sorted) // 2)
        if sample_idx < len(images_sorted):
            samples_dir = results_dir / "samples"
            samples_dir.mkdir(exist_ok=True)
            sample_img = cv2.imread(str(images_sorted[sample_idx]),
                                     cv2.IMREAD_GRAYSCALE)
            # NOTE: once degradation is added, apply it here before writing,
            # so the saved sample reflects what VO actually processed.
            sample_path = samples_dir / f"{tag}_f{sample_idx:04d}.png"
            cv2.imwrite(str(sample_path), sample_img)
            print(f"  Sample frame -> {sample_path}")
    except Exception as e:
        print(f"  WARNING: sample frame save failed: {e}")

    # --- Save trajectories ---
    est_tum_file = results_dir / f"est_{tag}.tum"
    poses_to_tum(est_poses, est_tum_file)
    print(f"\n  {len(est_poses)} estimated poses -> {est_tum_file}")

    # --- VO summary stats ---
    ok_count = sum(1 for m in metrics if m['status'] == 'ok')
    fail_count = len(metrics) - ok_count
    avg_inliers = float(np.mean([m['inliers'] for m in metrics
                                  if m['status'] == 'ok'])) if ok_count else 0
    avg_ratio = float(np.mean([m['inlier_ratio'] for m in metrics
                                if m['status'] == 'ok'])) if ok_count else 0

    print(f"\n  Pipeline: {ok_count} ok / {fail_count} failed frames")
    print(f"  Avg inliers (ok frames): {avg_inliers:.0f}")
    print(f"  Avg inlier ratio (ok frames): {avg_ratio:.2%}")

    # --- Evaluate with evo ---
    print(f"\n  Computing APE and RPE (Sim(3) alignment)...")
    ape_stats = None
    rpe_stats = None
    rpe200_stats = None
    try:
        ape_stats, rpe_stats, rpe200_stats, per_frame_eval = evaluate_trajectory(
            gt_tum_file, est_tum_file
        )

        print(f"\n  APE (Absolute Trajectory Error):")
        print(f"    mean:   {ape_stats['mean']:.4f} m")
        print(f"    median: {ape_stats['median']:.4f} m")
        print(f"    rmse:   {ape_stats['rmse']:.4f} m")
        print(f"    std:    {ape_stats['std']:.4f} m")
        print(f"    max:    {ape_stats['max']:.4f} m")

        print(f"\n  RPE (Relative Pose Error, delta=1 frame):")
        print(f"    mean:   {rpe_stats['mean']:.4f} m")
        print(f"    median: {rpe_stats['median']:.4f} m")
        print(f"    rmse:   {rpe_stats['rmse']:.4f} m")
        print(f"    std:    {rpe_stats['std']:.4f} m")
        print(f"    max:    {rpe_stats['max']:.4f} m")

        if rpe200_stats is not None:
            print(f"\n  RPE-200 (per-200-frame drift, TartanAir convention):")
            print(f"    mean:   {rpe200_stats['mean']:.4f} m  ({rpe200_stats['mean']*100:.2f} cm per 200 frames)")
            print(f"    rmse:   {rpe200_stats['rmse']:.4f} m")
            print(f"    max:    {rpe200_stats['max']:.4f} m")

        # Merge per-frame APE/RPE into metrics
        # metrics covers frames 1..n-1, per_frame_eval covers frames 0..n-1
        eval_lookup = {e['frame']: e for e in per_frame_eval}
        for m in metrics:
            f = m['frame']
            if f in eval_lookup:
                m['ape'] = eval_lookup[f]['ape']
                m['rpe'] = eval_lookup[f]['rpe']
            else:
                m['ape'] = None
                m['rpe'] = None

    except Exception as e:
        print(f"  WARNING: evo evaluation failed: {e}")
        print(f"  Trajectories saved — run evo manually:")
        print(f"    evo_ape tum {gt_tum_file} {est_tum_file} --align --correct_scale")

    # --- Save per-frame metrics (now includes APE/RPE) ---
    metrics_file = results_dir / f"metrics_{tag}.csv"
    save_metrics(metrics, metrics_file)
    print(f"\n  Per-frame metrics -> {metrics_file}")

    # --- Save summary JSON ---
    summary = {
        'sequence': {
            'env': args.env,
            'difficulty': args.difficulty,
            'seq': args.seq,
            'n_frames': len(est_poses),
        },
        'parameters': {
            'nfeatures': args.nfeatures,
            'lowe_ratio': args.lowe_ratio,
            'ransac_thresh': args.ransac_thresh,
        },
        'pipeline': {
            'ok_frames': ok_count,
            'failed_frames': fail_count,
            'failure_rate': round(fail_count / len(metrics), 4) if metrics else 0,
            'avg_inliers': round(avg_inliers, 1),
            'avg_inlier_ratio': round(avg_ratio, 4),
        },
    }
    if ape_stats is not None:
        summary['ape'] = {k: round(v, 6) for k, v in ape_stats.items()}
        summary['rpe'] = {k: round(v, 6) for k, v in rpe_stats.items()}
    if rpe200_stats is not None:
        summary['rpe200'] = {k: round(v, 6) for k, v in rpe200_stats.items()}
        summary['rpe200']['_note'] = "per-200-frame translational drift in meters; see TartanAir paper (Wang 2020)"

    summary_file = results_dir / f"summary_{tag}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary -> {summary_file}")

    return 0


if __name__ == "__main__":
    exit(main())
