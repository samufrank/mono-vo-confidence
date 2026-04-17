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
cv2.setNumThreads(1)  # Force single-threaded for deterministic RANSAC

# === TartanAir Intrinsics (640x480, fixed across all sequences) ===
K = np.array([
    [320.0,   0.0, 320.0],
    [  0.0, 320.0, 240.0],
    [  0.0,   0.0,   1.0]
])
FOCAL = 320.0
PP = (320.0, 240.0)


# === Image Corruption Module ===
#
# Parameter conventions follow ImageNet-C (Hendrycks & Dietterich, ICLR 2019)
# wherever sensible — same corruption names, same severity tables, same
# [0,1] float intermediate representation.
#
# Deviations from ImageNet-C are explicit:
#   * brightness: we DARKEN (multiplicative factor < 1), not brighten.
#     Low-light is the VO-relevant failure mode. ImageNet-C's brightness
#     adds to HSV-V; ours multiplies linear intensity. Severity table
#     is ours, not IN-C's.
#   * shot_noise: kept on IN-C scale (lambda param). This models photon-counting
#     sensor noise and is physically the right noise model for low-light.
#
# Each corruption function signature: (img_u8, param, rng) -> img_u8
#   img_u8: HxW uint8 grayscale (or HxWx3 if we ever switch to color)
#   param: float, the continuous severity knob
#   rng: numpy.random.Generator for stochastic corruptions (ignored otherwise)

# ImageNet-C severity tables (severity 1..5 -> parameter value)
IMAGENET_C_SEVERITY = {
    'gaussian_blur':  [1.0, 2.0, 3.0, 4.0, 6.0],    # sigma in pixels
    'gaussian_noise': [0.08, 0.12, 0.18, 0.26, 0.38], # sigma in [0,1] space
    'shot_noise':     [60.0, 25.0, 12.0, 5.0, 3.0],   # lambda (LOWER = noisier)
    'brightness':     [0.8, 0.6, 0.4, 0.25, 0.1],    # multiplicative factor (DARKEN; ours, not IN-C)
    'contrast':       [0.4, 0.3, 0.2, 0.1, 0.05],    # IN-C: pulls toward image mean
}


def _corrupt_gaussian_blur(img_u8, sigma, rng):
    """Apply Gaussian blur. sigma=0 is a no-op."""
    if sigma <= 0:
        return img_u8
    # ksize=(0,0) lets OpenCV compute kernel size from sigma
    return cv2.GaussianBlur(img_u8, (0, 0), sigmaX=float(sigma))


def _corrupt_gaussian_noise(img_u8, sigma_01, rng):
    """Additive Gaussian noise in [0,1] space (ImageNet-C convention).
    sigma_01=0.1 means std of 0.1 in [0,1] space, i.e., ~25 gray levels."""
    if sigma_01 <= 0:
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    noise = rng.normal(0.0, float(sigma_01), size=x.shape).astype(np.float32)
    x = np.clip(x + noise, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_shot_noise(img_u8, lam, rng):
    """Poisson (shot) noise. Lower lambda = noisier, matching IN-C convention.
    Physical model: each pixel intensity x in [0,1] produces Poisson(x*lam)
    photons, rescaled back. This is the right noise model for low-light sensors."""
    if lam <= 0 or not np.isfinite(lam):
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    # rng.poisson can't take a scalar lam with per-pixel mean, so we use
    # per-pixel lam = x * base_lam
    sampled = rng.poisson(lam=x * float(lam)).astype(np.float32) / float(lam)
    x = np.clip(sampled, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_brightness(img_u8, factor, rng):
    """Multiplicative darkening. factor=1.0 is no-op, factor=0.5 is half brightness.
    Operates in linear [0,1] space (no gamma correction; TartanAir is rendered).
    NOTE: This DEVIATES from ImageNet-C, which brightens. VO's failure mode
    under illumination change is low-light, not overexposure."""
    if factor == 1.0:
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    x = np.clip(x * float(factor), 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_contrast(img_u8, c, rng):
    """Reduce contrast by pulling pixels toward image mean (IN-C convention).
    c=1.0 is no-op, c=0.1 is aggressive contrast reduction."""
    if c == 1.0:
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    mean = x.mean()
    x = np.clip((x - mean) * float(c) + mean, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


CORRUPTIONS = {
    'none':           (None, None),
    'gaussian_blur':  (_corrupt_gaussian_blur,  'sigma (pixels)'),
    'gaussian_noise': (_corrupt_gaussian_noise, 'sigma in [0,1] space'),
    'shot_noise':     (_corrupt_shot_noise,     'lambda (lower=noisier)'),
    'brightness':     (_corrupt_brightness,     'multiplicative factor (our convention: darken)'),
    'contrast':       (_corrupt_contrast,       'contrast multiplier (IN-C convention)'),
}


def apply_corruption(img_u8, corruption_name, param, base_seed, frame_idx):
    """Apply a corruption to a single frame.

    Determinism: each frame gets its own seeded RNG derived from (base_seed, frame_idx),
    so re-runs reproduce bit-identical frames regardless of --max-frames or iteration order.
    """
    if corruption_name == 'none' or corruption_name is None:
        return img_u8
    if corruption_name not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption: {corruption_name}. "
                         f"Valid: {list(CORRUPTIONS.keys())}")
    fn, _ = CORRUPTIONS[corruption_name]
    if fn is None:
        return img_u8
    rng = np.random.default_rng(base_seed + frame_idx)
    return fn(img_u8, param, rng)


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
           nfeatures=2000, corruption='none', param=None, base_seed=42):
    """Run monocular SIFT VO on sequential images.

    Args:
        image_dir: Path to directory of left images (*.png)
        max_frames: Process at most this many frames (None = all)
        lowe_ratio: Lowe's ratio test threshold
        ransac_thresh: RANSAC inlier threshold in pixels
        nfeatures: Max SIFT features per frame
        corruption: name from CORRUPTIONS dict ('none' to skip)
        param: continuous parameter value for the corruption
        base_seed: RNG seed for stochastic corruptions (per-frame derived)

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
    if corruption != 'none':
        print(f"  Corruption: {corruption}, param={param}, base_seed={base_seed}")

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
    prev_img = apply_corruption(prev_img, corruption, param, base_seed, frame_idx=0)
    prev_kp, prev_desc = sift.detectAndCompute(prev_img, None)

    for i in range(1, n):
        t_frame_start = time.perf_counter()
        curr_img = cv2.imread(str(images[i]), cv2.IMREAD_GRAYSCALE)
        if curr_img is None:
            print(f"  Frame {i}: failed to read image, skipping")
            estimated_poses.append(T_wc.copy())
            continue
        curr_img = apply_corruption(curr_img, corruption, param, base_seed, frame_idx=i)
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
        cv2.setRNGSeed(42 + i)  # per-frame determinsitic RANSAC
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

    # --- Corruption / degradation flags ---
    parser.add_argument("--corruption", default="none",
                        choices=list(CORRUPTIONS.keys()),
                        help="Image corruption to apply on read")
    corruption_level = parser.add_mutually_exclusive_group()
    corruption_level.add_argument("--param", type=float, default=None,
                                  help="Continuous corruption parameter "
                                       "(mutually exclusive with --severity)")
    corruption_level.add_argument("--severity", type=int, default=None,
                                  choices=[1, 2, 3, 4, 5],
                                  help="ImageNet-C severity level 1-5 "
                                       "(mutually exclusive with --param)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed for stochastic corruptions "
                             "(per-frame derived: seed+frame_idx)")

    args = parser.parse_args()

    # Resolve corruption parameter: either --param directly, or --severity via IN-C table
    if args.corruption == 'none':
        corruption_param = None
    elif args.severity is not None:
        if args.corruption not in IMAGENET_C_SEVERITY:
            print(f"ERROR: --severity requires a corruption with an IN-C severity table. "
                  f"'{args.corruption}' doesn't have one. Use --param instead.")
            return 1
        corruption_param = IMAGENET_C_SEVERITY[args.corruption][args.severity - 1]
        print(f"Resolved --severity {args.severity} -> param={corruption_param} "
              f"for corruption={args.corruption}")
    elif args.param is not None:
        corruption_param = args.param
    else:
        print(f"ERROR: --corruption={args.corruption} requires either --param or --severity")
        return 1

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

    # === Build output directory hierarchy ===
    #
    # Layout:
    #   results/{env}_{difficulty}_{seq}/
    #     gt.tum                              <- shared across all runs on this sequence
    #     clean/                              <- default-parameter clean baseline
    #       est.tum, metrics.csv, summary.json, sample_f0100.png
    #     gaussian_blur/
    #       blur2/                            <- one subdir per corruption+param combo
    #         est.tum, metrics.csv, summary.json, sample_f0100.png
    #     nf1500/                             <- parameter overrides without corruption
    #       est.tum, ...
    #
    # This layout is self-organizing: new runs create new subdirectories without
    # touching existing results.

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
    CORRUPTION_SHORT = {
        'gaussian_blur':  'blur',
        'gaussian_noise': 'noise',
        'shot_noise':     'shot',
        'brightness':     'bright',
        'contrast':       'ctr',
    }

    # Sequence directory: results/{env}_{difficulty}_{seq}/
    seq_tag = f"{args.env}_{args.difficulty}_{args.seq}"
    seq_dir = results_dir / seq_tag

    # Run subdirectory: determined by what's non-default
    run_parts = []
    for knob, default_val in DEFAULTS.items():
        actual = getattr(args, knob)
        if actual != default_val:
            run_parts.append(f"{SHORT_NAMES[knob]}{actual}")

    if args.corruption != 'none':
        short = CORRUPTION_SHORT.get(args.corruption, args.corruption)
        param_str = f"{corruption_param:g}"
        corruption_subdir = f"{short}{param_str}"
        if run_parts:
            # Non-default params + corruption: e.g. gaussian_blur/nf1500_blur2
            run_dir = seq_dir / args.corruption / ("_".join(run_parts) + "_" + corruption_subdir)
        else:
            # Default params + corruption: e.g. gaussian_blur/blur2
            run_dir = seq_dir / args.corruption / corruption_subdir
    elif run_parts:
        # Non-default params, no corruption: e.g. nf1500/
        run_dir = seq_dir / "_".join(run_parts)
    else:
        # Everything default: clean baseline
        run_dir = seq_dir / "clean"

    run_dir.mkdir(parents=True, exist_ok=True)

    # Human-readable tag for console output (not used in file paths)
    tag = str(run_dir.relative_to(results_dir)).replace('/', '_')
    print(f"Run tag: {tag}")
    print(f"Output dir: {run_dir}")

    # --- Load and convert ground truth ---
    # GT is shared per sequence — lives at seq_dir/gt.tum, written once.
    print(f"\nLoading ground truth from {pose_file}")
    gt_poses = load_tartanair_gt(pose_file)
    gt_tum_file = seq_dir / "gt.tum"
    if not gt_tum_file.exists() or args.max_frames is not None:
        seq_dir.mkdir(parents=True, exist_ok=True)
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
        corruption=args.corruption,
        param=corruption_param,
        base_seed=args.seed,
    )

    # Truncate GT if needed (--max-frames)
    if len(gt_poses) > len(est_poses):
        gt_poses = gt_poses[:len(est_poses)]
        poses_to_tum(gt_poses, gt_tum_file)

    # --- Save a sample frame for visual sanity check / paper figures ---
    # Applies the same corruption the pipeline used, so what's saved is what VO saw.
    try:
        images_sorted = sorted(image_dir.glob("*.png"))
        if args.max_frames is not None:
            images_sorted = images_sorted[:args.max_frames]
        sample_idx = min(100, len(images_sorted) // 2)
        if sample_idx < len(images_sorted):
            sample_img = cv2.imread(str(images_sorted[sample_idx]),
                                     cv2.IMREAD_GRAYSCALE)
            sample_img = apply_corruption(sample_img, args.corruption,
                                           corruption_param, args.seed, sample_idx)
            sample_path = run_dir / f"sample_f{sample_idx:04d}.png"
            cv2.imwrite(str(sample_path), sample_img)
            print(f"  Sample frame -> {sample_path}")
    except Exception as e:
        print(f"  WARNING: sample frame save failed: {e}")

    # --- Save trajectories ---
    est_tum_file = run_dir / "est.tum"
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

    # --- Compute per-frame GT translation magnitudes ---
    # Allows downstream analysis to separate motion-induced from degradation-induced
    # failures without needing to cross-reference the GT TUM file.
    for m in metrics:
        f = m['frame']
        if f < len(gt_poses) and f >= 1:
            t_curr = gt_poses[f][:3, 3]
            t_prev = gt_poses[f - 1][:3, 3]
            m['gt_translation'] = float(np.linalg.norm(t_curr - t_prev))
        else:
            m['gt_translation'] = None

    # --- Save per-frame metrics (now includes APE/RPE/gt_translation) ---
    metrics_file = run_dir / "metrics.csv"
    save_metrics(metrics, metrics_file)
    print(f"\n  Per-frame metrics -> {metrics_file}")

    # --- Keypoint statistics ---
    kp_counts = [m['kp_curr'] for m in metrics]
    kp_stats = {
        'mean': round(float(np.mean(kp_counts)), 1),
        'median': round(float(np.median(kp_counts)), 1),
        'min': int(np.min(kp_counts)),
        'max': int(np.max(kp_counts)),
    }

    # --- RPE on ok-frames only (avoids held-pose contamination) ---
    rpe_ok_stats = None
    ok_rpes = [m['rpe'] for m in metrics
               if m['status'] == 'ok' and m.get('rpe') is not None]
    if ok_rpes:
        ok_rpes_arr = np.array(ok_rpes)
        rpe_ok_stats = {
            'mean': round(float(ok_rpes_arr.mean()), 6),
            'median': round(float(np.median(ok_rpes_arr)), 6),
            'rmse': round(float(np.sqrt((ok_rpes_arr**2).mean())), 6),
            'std': round(float(ok_rpes_arr.std()), 6),
            'min': round(float(ok_rpes_arr.min()), 6),
            'max': round(float(ok_rpes_arr.max()), 6),
            'n_frames': len(ok_rpes),
            '_note': 'RPE-1 computed only on frames with status=ok; '
                     'avoids held-pose zeros contaminating the mean',
        }
        print(f"\n  RPE-1 (ok frames only, n={len(ok_rpes)}):")
        print(f"    mean:   {rpe_ok_stats['mean']:.4f} m")
        print(f"    median: {rpe_ok_stats['median']:.4f} m")
        print(f"    rmse:   {rpe_ok_stats['rmse']:.4f} m")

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
        'degradation': {
            'corruption': args.corruption,
            'param': corruption_param,
            'severity': args.severity,  # None if --param was used directly
            'seed': args.seed,
            'reference': 'Hendrycks & Dietterich 2019 (ImageNet-C)',
            'notes': 'brightness deviates from IN-C (darkens, not brightens). '
                     'Applied in float [0,1] space, clipped, cast to uint8. '
                     'Per-frame RNG: seed + frame_idx for determinism.',
        },
        'pipeline': {
            'ok_frames': ok_count,
            'failed_frames': fail_count,
            'failure_rate': round(fail_count / len(metrics), 4) if metrics else 0,
            'avg_inliers': round(avg_inliers, 1),
            'avg_inlier_ratio': round(avg_ratio, 4),
            'kp_curr': kp_stats,
        },
    }
    if ape_stats is not None:
        summary['ape'] = {k: round(v, 6) for k, v in ape_stats.items()}
        summary['rpe'] = {k: round(v, 6) for k, v in rpe_stats.items()}
    if rpe_ok_stats is not None:
        summary['rpe_ok'] = rpe_ok_stats
    if rpe200_stats is not None:
        summary['rpe200'] = {k: round(v, 6) for k, v in rpe200_stats.items()}
        summary['rpe200']['_note'] = "per-200-frame translational drift in meters; see TartanAir paper (Wang 2020)"

    summary_file = run_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary -> {summary_file}")

    return 0


if __name__ == "__main__":
    exit(main())
