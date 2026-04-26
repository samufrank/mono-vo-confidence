#!/usr/bin/env python3
"""
Monocular VO pipeline on TartanAir with selectable frontend.

Frontends:
    sift        : cv2.SIFT + BFMatcher + Lowe's ratio (default)
    superpoint  : SuperPoint + LightGlue (pretrained, no fine-tuning)

Usage:
    python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000
    python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 --frontend superpoint

    # Quick test on 50 frames:
    python src/vo_pipeline.py --frontend superpoint --max-frames 50

Output hierarchy:
    results/{seq_tag}/
      gt.tum                                   # shared across frontends
      {frontend}/
        clean/                                 # default parameters, no corruption
          est.tum, metrics.csv, summary.json, sample_f*.png
        {corruption}/{corruption_param}/
          est.tum, metrics.csv, summary.json, sample_f*.png

Author: Sam Ehrle
Course: EEE515 Spring 2026, ASU
"""

import argparse
import csv
import cv2
import json
import numpy as np
import time
from collections import deque
from pathlib import Path
from scipy.spatial.transform import Rotation

# Deterministic RANSAC — same results every run
cv2.setRNGSeed(42)
cv2.setNumThreads(1)  # Force single-threaded for deterministic RANSAC

# === Camera Intrinsics ===
# These defaults are TartanAir's published intrinsics for all 640x480 sequences.
# For other inputs (iPhone, custom captures), pass --fx --fy --cx --cy on the CLI.
# fx=fy=320 corresponds to ~90 deg horizontal FOV at 640px width.
DEFAULT_FX = 320.0
DEFAULT_FY = 320.0
DEFAULT_CX = 320.0
DEFAULT_CY = 240.0


def make_K(fx, fy, cx, cy):
    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)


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

# ImageNet-C severity tables (severity 1..5 -> parameter value)
IMAGENET_C_SEVERITY = {
    'gaussian_blur':  [1.0, 2.0, 3.0, 4.0, 6.0],      # sigma in pixels
    'gaussian_noise': [0.08, 0.12, 0.18, 0.26, 0.38], # sigma in [0,1] space
    'shot_noise':     [60.0, 25.0, 12.0, 5.0, 3.0],   # lambda (LOWER = noisier)
    'brightness':     [0.8, 0.6, 0.4, 0.25, 0.1],     # multiplicative factor (DARKEN; ours, not IN-C)
    'contrast':       [0.4, 0.3, 0.2, 0.1, 0.05],     # IN-C: pulls toward image mean
}


def _corrupt_gaussian_blur(img_u8, sigma, rng):
    if sigma <= 0:
        return img_u8
    return cv2.GaussianBlur(img_u8, (0, 0), sigmaX=float(sigma))


def _corrupt_gaussian_noise(img_u8, sigma_01, rng):
    if sigma_01 <= 0:
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    noise = rng.normal(0.0, float(sigma_01), size=x.shape).astype(np.float32)
    x = np.clip(x + noise, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_shot_noise(img_u8, lam, rng):
    if lam <= 0 or not np.isfinite(lam):
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    sampled = rng.poisson(lam=x * float(lam)).astype(np.float32) / float(lam)
    x = np.clip(sampled, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_brightness(img_u8, factor, rng):
    if factor == 1.0:
        return img_u8
    x = img_u8.astype(np.float32) / 255.0
    x = np.clip(x * float(factor), 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _corrupt_contrast(img_u8, c, rng):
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


# === Frame Source ===
#
# Unified iterator over input frames. Two input modes:
#   - directory of .png/.jpg images (TartanAir, custom dumps)
#   - video file (.mp4, .mov, .avi — anything cv2.VideoCapture can decode)
#
# Yields (frame_idx, gray_uint8_image) regardless of source. Frame index
# is sequential starting at 0; for image directories, alphabetical order
# determines indexing.

def iter_frames(input_path, max_frames=None):
    """Yield (frame_idx, gray_uint8_image) from a directory of images or a video file."""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input not found: {p}")
    if p.is_dir():
        imgs = []
        for ext in ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG'):
            imgs.extend(p.glob(ext))
        imgs = sorted(imgs)
        if not imgs:
            raise FileNotFoundError(f"No images found in {p}")
        if max_frames is not None:
            imgs = imgs[:max_frames]
        for i, ip in enumerate(imgs):
            img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            yield i, img
    elif p.is_file():
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {p}")
        try:
            i = 0
            while True:
                if max_frames is not None and i >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                if frame.ndim == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield i, frame
                i += 1
        finally:
            cap.release()
    else:
        raise ValueError(f"Input is neither a directory nor a file: {p}")


def count_frames(input_path, max_frames=None):
    """Cheap upper-bound count; for video, may be approximate."""
    p = Path(input_path)
    if p.is_dir():
        n = sum(1 for _ in p.glob('*.png')) + sum(1 for _ in p.glob('*.jpg')) + sum(1 for _ in p.glob('*.jpeg'))
    elif p.is_file():
        cap = cv2.VideoCapture(str(p))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
    else:
        n = 0
    if max_frames is not None:
        n = min(n, max_frames)
    return n


# === I/O Utilities ===

def get_sequence_dir(data_root, env, difficulty, seq):
    p1 = Path(data_root) / env / difficulty / seq
    if p1.exists():
        return p1
    p2 = Path(data_root) / env / env / difficulty / seq
    if p2.exists():
        return p2
    raise FileNotFoundError(
        f"Sequence not found at {p1} or {p2}.\n"
        f"  Check --data-root, --env, --difficulty, --seq"
    )


def load_tartanair_gt(pose_file):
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
    with open(output_file, 'w') as f:
        for i, T in enumerate(poses):
            t = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{i} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def save_metrics(metrics, output_file):
    """Write per-frame metrics to CSV.
    Uses union of keys across all rows so that frames with partial metrics
    (e.g. early-fail without matcher signals) don't get silently truncated."""
    if not metrics:
        return
    all_keys = []
    seen = set()
    for m in metrics:
        for k in m.keys():
            if k not in seen:
                all_keys.append(k)
                seen.add(k)
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
        writer.writeheader()
        for m in metrics:
            writer.writerow(m)


def spatial_entropy_4x4(pts, img_w=640, img_h=480, grid=4):
    """Shannon entropy of matched-keypoint spatial distribution on a
    grid x grid image grid, normalized by log(grid^2) so result is in [0,1].

    H=1 means matches perfectly uniformly distributed across cells.
    H=0 means all matches in a single cell.

    Low entropy indicates ill-conditioned pose estimation: clustered
    correspondences provide weak constraints on rotation axes perpendicular
    to the cluster direction.
    """
    if pts is None or len(pts) < 2:
        return 0.0
    pts = np.asarray(pts, dtype=np.float64)
    col = np.clip((pts[:, 0] / img_w * grid).astype(int), 0, grid - 1)
    row = np.clip((pts[:, 1] / img_h * grid).astype(int), 0, grid - 1)
    cell = row * grid + col
    counts = np.bincount(cell, minlength=grid * grid).astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    nz = p[p > 0]
    h = -(nz * np.log(nz)).sum()
    return float(h / np.log(grid * grid))


# === Evaluation ===

def evaluate_trajectory(gt_tum_file, est_tum_file):
    import copy
    from evo.core import metrics as evo_metrics
    from evo.core import sync
    from evo.core.metrics import PoseRelation, Unit
    from evo.tools import file_interface

    traj_ref = file_interface.read_tum_trajectory_file(str(gt_tum_file))
    traj_est = file_interface.read_tum_trajectory_file(str(est_tum_file))
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

    traj_est_aligned = copy.deepcopy(traj_est)
    traj_est_aligned.align(traj_ref, correct_scale=True)

    ape_metric = evo_metrics.APE(PoseRelation.translation_part)
    ape_metric.process_data((traj_ref, traj_est_aligned))
    ape_stats = ape_metric.get_all_statistics()
    ape_errors = ape_metric.error

    rpe_metric = evo_metrics.RPE(
        PoseRelation.translation_part,
        delta=1, delta_unit=Unit.frames, all_pairs=False
    )
    rpe_metric.process_data((traj_ref, traj_est_aligned))
    rpe_stats = rpe_metric.get_all_statistics()
    rpe_errors = rpe_metric.error

    rpe200_stats = None
    try:
        rpe200_metric = evo_metrics.RPE(
            PoseRelation.translation_part,
            delta=200, delta_unit=Unit.frames, all_pairs=False
        )
        rpe200_metric.process_data((traj_ref, traj_est_aligned))
        rpe200_stats = rpe200_metric.get_all_statistics()
    except Exception as e:
        print(f"  RPE-200 skipped: {e}")

    per_frame = []
    for i in range(len(ape_errors)):
        per_frame.append({
            'frame': i,
            'ape': float(ape_errors[i]),
            'rpe': float(rpe_errors[i]) if i < len(rpe_errors) else None,
        })

    rpe200_dict = dict(rpe200_stats) if rpe200_stats is not None else None
    return dict(ape_stats), dict(rpe_stats), rpe200_dict, per_frame


# === SuperPoint + LightGlue helpers ===

# LG_METRIC_KEYS — canonical list of LightGlue signal columns. Kept in one place
# so that filling with sentinel values in early-fail paths and documenting in
# summary.json stay consistent.
LG_METRIC_KEYS = [
    'lg_kp0', 'lg_kp1',
    'lg_n_matches',
    'lg_score_mean', 'lg_score_median', 'lg_score_p25', 'lg_score_p75',
    'lg_score_std', 'lg_score_min',
    'lg_frac_matched0', 'lg_frac_matched1',
    'lg_match0_mean', 'lg_match1_mean',
    'lg_stop',
    'lg_prune0_mean', 'lg_prune1_mean',
    'lg_infer_ms',
]


def _empty_lg_metrics(n0=0, n1=0):
    """Sentinel values for frames where LightGlue didn't actually run
    (e.g. SuperPoint found too few keypoints to feed the matcher)."""
    d = {k: 0.0 for k in LG_METRIC_KEYS}
    d['lg_kp0'] = int(n0)
    d['lg_kp1'] = int(n1)
    d['lg_n_matches'] = 0
    d['lg_stop'] = -1  # sentinel: matcher did not run
    return d


def _to_sp_tensor(img_u8, device):
    """Grayscale uint8 HxW -> float tensor 1xHxW in [0,1]."""
    import torch
    return (torch.from_numpy(img_u8).float().unsqueeze(0) / 255.0).to(device)


def _sp_extract(extractor, img_u8, device):
    """Run SuperPoint. Returns feats dict (with batch dim)."""
    import torch
    t = _to_sp_tensor(img_u8, device)
    with torch.inference_mode():
        feats = extractor.extract(t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return feats


def _lg_match(lg_matcher, feats0, feats1, rbd_fn):
    """Run LightGlue. Returns (matched_pts0, matched_pts1, lg_metrics).

    matched_pts0/1 are (M, 2) float32 numpy arrays in pixel coords.
    lg_metrics is a dict with keys matching LG_METRIC_KEYS.
    """
    import torch

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = lg_matcher({'image0': feats0, 'image1': feats1})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000

    out_r = rbd_fn(out)
    f0_r = rbd_fn(feats0)
    f1_r = rbd_fn(feats1)

    matches = out_r['matches']                    # (M, 2)
    scores = out_r['scores']                      # (M,)
    matching_scores0 = out_r['matching_scores0']  # (N0,)
    matching_scores1 = out_r['matching_scores1']  # (N1,)
    matches0 = out_r['matches0']                  # (N0,) index-into-1 or -1
    matches1 = out_r['matches1']                  # (N1,) index-into-0 or -1
    prune0 = out_r['prune0']                      # (N0,)
    prune1 = out_r['prune1']                      # (N1,)
    stop = out_r['stop']                          # python int

    n0 = int(f0_r['keypoints'].shape[0])
    n1 = int(f1_r['keypoints'].shape[0])
    m_count = int(matches.shape[0])

    # Matched pixel coords (feed to findEssentialMat)
    if m_count > 0:
        kp0 = f0_r['keypoints'][matches[:, 0]].cpu().numpy().astype(np.float32)
        kp1 = f1_r['keypoints'][matches[:, 1]].cpu().numpy().astype(np.float32)
    else:
        kp0 = np.zeros((0, 2), dtype=np.float32)
        kp1 = np.zeros((0, 2), dtype=np.float32)

    # Score distribution
    if m_count > 0:
        s = scores.float()
        score_mean = float(s.mean().item())
        score_median = float(s.median().item())
        score_p25 = float(torch.quantile(s, 0.25).item())
        score_p75 = float(torch.quantile(s, 0.75).item())
        score_std = float(s.std().item()) if m_count > 1 else 0.0
        score_min = float(s.min().item())
    else:
        score_mean = score_median = score_p25 = score_p75 = score_std = score_min = 0.0

    # Fraction of keypoints that got any match (σ_i proxy)
    frac_matched0 = float((matches0 > -1).float().mean().item()) if n0 else 0.0
    frac_matched1 = float((matches1 > -1).float().mean().item()) if n1 else 0.0

    # Composite matchability signal (σ_i × assignment quality, 0 for unmatched)
    match0_mean = float(matching_scores0.float().mean().item()) if n0 else 0.0
    match1_mean = float(matching_scores1.float().mean().item()) if n1 else 0.0

    # Adaptive-width: prune[i] = layer at which keypoint i was processed last.
    # Default = 1 means kept through layer 0 only (never actively pruned).
    prune0_mean = float(prune0.float().mean().item()) if n0 else 0.0
    prune1_mean = float(prune1.float().mean().item()) if n1 else 0.0

    # stop is a Python int (depth_confidence aggregates across the batch).
    stop_val = int(stop) if isinstance(stop, int) else int(stop.item() if hasattr(stop, 'item') else stop)

    lg_metrics = {
        'lg_kp0': n0,
        'lg_kp1': n1,
        'lg_n_matches': m_count,
        'lg_score_mean': score_mean,
        'lg_score_median': score_median,
        'lg_score_p25': score_p25,
        'lg_score_p75': score_p75,
        'lg_score_std': score_std,
        'lg_score_min': score_min,
        'lg_frac_matched0': frac_matched0,
        'lg_frac_matched1': frac_matched1,
        'lg_match0_mean': match0_mean,
        'lg_match1_mean': match1_mean,
        'lg_stop': stop_val,
        'lg_prune0_mean': prune0_mean,
        'lg_prune1_mean': prune1_mean,
        'lg_infer_ms': infer_ms,
    }
    return kp0, kp1, lg_metrics


# === VO Pipeline ===

def run_vo(input_path, frontend='sift', max_frames=None, lowe_ratio=0.75,
           ransac_thresh=1.0, nfeatures=2000, corruption='none', param=None,
           base_seed=42, fx=DEFAULT_FX, fy=DEFAULT_FY,
           cx=DEFAULT_CX, cy=DEFAULT_CY,
           pose_buf_k=5, pose_buf_min=3,
           sample_frame_idx=None, sample_save_path=None):
    """Run monocular VO on sequential images or a video.

    Args:
        input_path: Path to image directory or video file.
        frontend: 'sift' (cv2.SIFT + BFMatcher + Lowe) or
                  'superpoint' (SuperPoint + LightGlue)
        nfeatures: max features per frame. For SIFT: cv2.SIFT_create(nfeatures=...).
                   For SuperPoint: max_num_keypoints=...
        fx, fy, cx, cy: camera intrinsics (defaults: TartanAir 640x480).
        pose_buf_k: rolling buffer length for pose temporal consistency.
        pose_buf_min: minimum buffer fill before computing temporal deviations.
        sample_frame_idx, sample_save_path: if set, save the corrupted frame at this
            index (1-based in the loop, since 0 is the prev_img init) for visualization.

    Returns:
        estimated_poses: list of 4x4 camera-to-world matrices
        metrics: list of per-frame metric dicts
    """
    n_total = count_frames(input_path, max_frames)
    print(f"Processing up to {n_total} frames from {input_path}")
    print(f"  Frontend: {frontend}")
    print(f"  Intrinsics: fx={fx} fy={fy} cx={cy} cy={cy}")

    K = make_K(fx, fy, cx, cy)
    pp = (cx, cy)
    # findEssentialMat / recoverPose use a single 'focal' scalar — for non-square
    # pixels we'd need the K-matrix overload. iPhone and TartanAir both have
    # square pixels (fx ≈ fy) so the geometric mean is exact in our cases.
    focal = float(np.sqrt(fx * fy))

    # --- Frontend initialization ---
    sift = bf = None
    extractor = lg_matcher = rbd_fn = None
    device = 'cpu'

    if frontend == 'sift':
        print(f"  SIFT nfeatures={nfeatures}, Lowe ratio={lowe_ratio}, "
              f"RANSAC thresh={ransac_thresh}px")
        sift = cv2.SIFT_create(nfeatures=nfeatures)
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    elif frontend == 'superpoint':
        import torch
        from lightglue import LightGlue, SuperPoint
        from lightglue.utils import rbd as _rbd
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  SuperPoint max_keypoints={nfeatures}, LightGlue (pretrained), "
              f"device={device}, RANSAC thresh={ransac_thresh}px")
        extractor = SuperPoint(max_num_keypoints=nfeatures).eval().to(device)
        lg_matcher = LightGlue(features='superpoint').eval().to(device)
        rbd_fn = _rbd
    else:
        raise ValueError(f"Unknown frontend: {frontend!r}")

    if corruption != 'none':
        print(f"  Corruption: {corruption}, param={param}, base_seed={base_seed}")

    # State
    T_wc = np.eye(4)
    estimated_poses = [T_wc.copy()]
    metrics = []

    # Pose temporal consistency buffers — only populated on ok frames.
    pose_buf_R_deg = deque(maxlen=pose_buf_k)
    pose_buf_t_dir = deque(maxlen=pose_buf_k)

    # --- Frame iteration ---
    frame_iter = iter_frames(input_path, max_frames)
    first = next(frame_iter, None)
    if first is None:
        raise FileNotFoundError(f"No frames produced from {input_path}")
    prev_idx, prev_img = first
    prev_img = apply_corruption(prev_img, corruption, param, base_seed, frame_idx=prev_idx)

    prev_kp = prev_desc = None
    prev_feats = None
    if frontend == 'sift':
        prev_kp, prev_desc = sift.detectAndCompute(prev_img, None)
    else:
        prev_feats = _sp_extract(extractor, prev_img, device)

    # --- Main loop ---
    for i, curr_img_raw in frame_iter:
        t_frame_start = time.perf_counter()
        if curr_img_raw is None:
            print(f"  Frame {i}: failed to read image, skipping")
            estimated_poses.append(T_wc.copy())
            continue
        curr_img = apply_corruption(curr_img_raw, corruption, param, base_seed, frame_idx=i)

        # Save corrupted sample frame inline if requested (works for video too)
        if sample_frame_idx is not None and i == sample_frame_idx and sample_save_path is not None:
            try:
                cv2.imwrite(str(sample_save_path), curr_img)
            except Exception as e:
                print(f"  WARNING: sample frame save failed: {e}")

        m = {
            'frame': i,
            'kp_prev': 0,
            'kp_curr': 0,
            'matches': 0,
            'inliers': 0,
            'inlier_ratio': 0.0,
            'status': 'pending',
            'time_ms': 0.0,
            'match_entropy_4x4': 0.0,
            'pose_R_angle_deg': -1.0,
            'pose_R_dev_deg': -1.0,
            'pose_t_dev_deg': -1.0,
        }

        pts_prev = pts_curr = None
        curr_kp = curr_desc = None
        curr_feats = None

        # --- Detection + matching (frontend-specific) ---
        if frontend == 'sift':
            curr_kp, curr_desc = sift.detectAndCompute(curr_img, None)
            m['kp_prev'] = len(prev_kp) if prev_kp is not None else 0
            m['kp_curr'] = len(curr_kp) if curr_kp is not None else 0

            good = []
            if (prev_desc is not None and curr_desc is not None
                    and len(prev_desc) >= 2 and len(curr_desc) >= 2):
                raw_matches = bf.knnMatch(prev_desc, curr_desc, k=2)
                good = [a for a, b in raw_matches
                        if a.distance < lowe_ratio * b.distance]
            m['matches'] = len(good)

            if len(good) < 8:
                print(f"  Frame {i}: only {len(good)} matches — holding pose")
                m['status'] = 'insufficient_matches'
                m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
                metrics.append(m)
                estimated_poses.append(T_wc.copy())
                prev_kp, prev_desc = curr_kp, curr_desc
                continue

            pts_prev = np.float32([prev_kp[g.queryIdx].pt for g in good])
            pts_curr = np.float32([curr_kp[g.trainIdx].pt for g in good])

        else:  # superpoint + lightglue
            curr_feats = _sp_extract(extractor, curr_img, device)
            n_prev_kp = int(prev_feats['keypoints'].shape[-2])
            n_curr_kp = int(curr_feats['keypoints'].shape[-2])
            m['kp_prev'] = n_prev_kp
            m['kp_curr'] = n_curr_kp

            # LightGlue needs at least a handful of keypoints on each side.
            # findEssentialMat needs 5 correspondences; 8 is the SIFT floor we
            # keep for consistency across frontends.
            if n_prev_kp < 4 or n_curr_kp < 4:
                m.update(_empty_lg_metrics(n_prev_kp, n_curr_kp))
                m['matches'] = 0
                m['status'] = 'insufficient_matches'
                print(f"  Frame {i}: too few keypoints ({n_prev_kp}, {n_curr_kp}) — holding pose")
                m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
                metrics.append(m)
                estimated_poses.append(T_wc.copy())
                prev_feats = curr_feats
                continue

            pts_prev, pts_curr, lg_m = _lg_match(
                lg_matcher, prev_feats, curr_feats, rbd_fn
            )
            m.update(lg_m)
            m['matches'] = lg_m['lg_n_matches']

            if pts_prev.shape[0] < 8:
                print(f"  Frame {i}: only {pts_prev.shape[0]} LG matches — holding pose")
                m['status'] = 'insufficient_matches'
                m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
                metrics.append(m)
                estimated_poses.append(T_wc.copy())
                prev_feats = curr_feats
                continue

        # --- Spatial distribution entropy of matched keypoints (signal 2) ---
        # Computed here so it's populated before any essential-matrix-failure exits.
        # Uses current-frame coordinates; prev-frame would be equivalent within
        # epsilon since these are matched pairs.
        m['match_entropy_4x4'] = spatial_entropy_4x4(pts_curr)

        # --- Essential matrix via RANSAC ---
        cv2.setRNGSeed(42 + i)
        E, mask_E = cv2.findEssentialMat(
            pts_prev, pts_curr,
            focal=focal, pp=pp,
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
            if frontend == 'sift':
                prev_kp, prev_desc = curr_kp, curr_desc
            else:
                prev_feats = curr_feats
            continue

        inliers = int(mask_E.sum())
        m['inliers'] = inliers
        m['inlier_ratio'] = inliers / m['matches'] if m['matches'] > 0 else 0.0

        # --- Recover R, t ---
        n_pose_inliers, R, t, mask_pose = cv2.recoverPose(
            E, pts_prev, pts_curr,
            focal=focal, pp=pp,
            mask=mask_E.copy()
        )

        if n_pose_inliers < 10:
            print(f"  Frame {i}: recoverPose chirality check left "
                  f"{n_pose_inliers} pts — holding pose")
            m['status'] = 'chirality_fail'
            m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
            metrics.append(m)
            estimated_poses.append(T_wc.copy())
            if frontend == 'sift':
                prev_kp, prev_desc = curr_kp, curr_desc
            else:
                prev_feats = curr_feats
            continue

        # --- Pose temporal consistency (signal 4) ---
        # Computed BEFORE accumulation so the deviation references the buffer's
        # state up to the previous frame, not contaminated by the current estimate.
        # Monocular t is unit-norm out of recoverPose, so we track direction only.
        # R magnitude is the axis-angle norm in degrees.
        R_trace = float(np.trace(R))
        R_angle_rad = float(np.arccos(np.clip((R_trace - 1.0) / 2.0, -1.0, 1.0)))
        R_angle_deg = float(np.degrees(R_angle_rad))
        t_dir = (t / (np.linalg.norm(t) + 1e-12)).flatten()

        if len(pose_buf_R_deg) >= pose_buf_min:
            R_med = float(np.median(pose_buf_R_deg))
            t_med = np.median(np.array(pose_buf_t_dir), axis=0)
            t_med = t_med / (np.linalg.norm(t_med) + 1e-12)
            R_dev = abs(R_angle_deg - R_med)
            t_dot = float(np.clip(np.dot(t_dir, t_med), -1.0, 1.0))
            t_dev = float(np.degrees(np.arccos(t_dot)))
        else:
            R_dev = -1.0
            t_dev = -1.0

        m['pose_R_angle_deg'] = R_angle_deg
        m['pose_R_dev_deg'] = R_dev
        m['pose_t_dev_deg'] = t_dev

        # Update buffer (only on ok frames — held poses are not pose estimates)
        pose_buf_R_deg.append(R_angle_deg)
        pose_buf_t_dir.append(t_dir.tolist())

        # --- Accumulate pose ---
        T_rel_inv = np.eye(4)
        T_rel_inv[:3, :3] = R.T
        T_rel_inv[:3, 3] = (-R.T @ t).flatten()
        T_wc = T_wc @ T_rel_inv

        m['status'] = 'ok'
        m['time_ms'] = (time.perf_counter() - t_frame_start) * 1000
        metrics.append(m)
        estimated_poses.append(T_wc.copy())

        if i % 50 == 0:
            pos = T_wc[:3, 3]
            print(f"  Frame {i:>4d}: {m['matches']:>4d} matches, "
                  f"{inliers:>4d} inliers ({m['inlier_ratio']*100:4.0f}%), "
                  f"pos=[{pos[0]:7.2f}, {pos[1]:7.2f}, {pos[2]:7.2f}]")

        # Advance
        if frontend == 'sift':
            prev_kp, prev_desc = curr_kp, curr_desc
        else:
            prev_feats = curr_feats

    return estimated_poses, metrics


# === Main ===

def main():
    parser = argparse.ArgumentParser(
        description="Monocular VO on TartanAir with SIFT or SuperPoint+LightGlue frontend",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data-root", default="data/tartanair",
                        help="Root of TartanAir dataset (TartanAir mode)")
    parser.add_argument("--env", default=None,
                        help="TartanAir environment name (TartanAir mode)")
    parser.add_argument("--difficulty", default=None,
                        choices=["Easy", "Hard"],
                        help="Trajectory difficulty (TartanAir mode)")
    parser.add_argument("--seq", default=None,
                        help="Sequence ID e.g. P000 (TartanAir mode)")

    # Custom input mode (alternative to TartanAir env/difficulty/seq)
    parser.add_argument("--input", default=None,
                        help="Path to image directory or video file (custom mode)")
    parser.add_argument("--tag", default=None,
                        help="Sequence tag for output organization (custom mode; "
                             "auto-derived from --input filename if omitted)")
    parser.add_argument("--gt-poses", default=None,
                        help="Optional path to TUM-format GT poses (custom mode)")
    parser.add_argument("--no-gt", action="store_true",
                        help="Skip GT loading and evo evaluation entirely")

    # Intrinsics — defaults match TartanAir (640x480)
    parser.add_argument("--fx", type=float, default=DEFAULT_FX,
                        help="Focal length x in pixels")
    parser.add_argument("--fy", type=float, default=DEFAULT_FY,
                        help="Focal length y in pixels")
    parser.add_argument("--cx", type=float, default=DEFAULT_CX,
                        help="Principal point x in pixels")
    parser.add_argument("--cy", type=float, default=DEFAULT_CY,
                        help="Principal point y in pixels")

    parser.add_argument("--max-frames", type=int, default=None,
                        help="Limit number of frames (for quick testing)")
    parser.add_argument("--results-dir", default="results",
                        help="Output directory for trajectories and metrics")
    parser.add_argument("--frontend", default="sift",
                        choices=["sift", "superpoint"],
                        help="Feature frontend")
    parser.add_argument("--nfeatures", type=int, default=2000,
                        help="Max features per frame (SIFT: nfeatures; SuperPoint: max_num_keypoints)")
    parser.add_argument("--lowe-ratio", type=float, default=0.75,
                        help="Lowe's ratio test threshold (SIFT only; ignored for SuperPoint)")
    parser.add_argument("--ransac-thresh", type=float, default=1.0,
                        help="RANSAC inlier threshold (pixels)")

    parser.add_argument("--corruption", default="none",
                        choices=list(CORRUPTIONS.keys()),
                        help="Image corruption to apply on read")
    corruption_level = parser.add_mutually_exclusive_group()
    corruption_level.add_argument("--param", type=float, default=None,
                                  help="Continuous corruption parameter "
                                       "(mutually exclusive with --severity)")
    corruption_level.add_argument("--severity", type=int, default=None,
                                  choices=[1, 2, 3, 4, 5],
                                  help="ImageNet-C severity level 1-5")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed for stochastic corruptions")

    args = parser.parse_args()

    # Resolve corruption parameter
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

    # === Resolve input source: TartanAir mode vs custom mode ===
    tartanair_mode = (args.env is not None and args.difficulty is not None
                      and args.seq is not None)
    custom_mode = (args.input is not None)

    if tartanair_mode and custom_mode:
        print("ERROR: specify either TartanAir mode (--env --difficulty --seq) "
              "or custom mode (--input), not both.")
        return 1
    if not tartanair_mode and not custom_mode:
        print("ERROR: must specify input. Either:\n"
              "  TartanAir: --env <name> --difficulty <Easy|Hard> --seq <Pxxx>\n"
              "  Custom:    --input <path-to-dir-or-video> [--tag <name>] [--gt-poses <tum>]")
        return 1

    if tartanair_mode:
        try:
            seq_dir_in = get_sequence_dir(args.data_root, args.env, args.difficulty, args.seq)
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            return 1
        input_path = seq_dir_in / "image_left"
        if not input_path.exists():
            print(f"ERROR: Image directory not found: {input_path}")
            return 1
        pose_file = seq_dir_in / "pose_left.txt"
        if not pose_file.exists() and not args.no_gt:
            print(f"ERROR: Pose file not found: {pose_file} (use --no-gt to skip)")
            return 1
        seq_tag = f"{args.env}_{args.difficulty}_{args.seq}"
        gt_poses_path = pose_file if pose_file.exists() else None
        # TartanAir uses pose_left.txt format (NED); the load_tartanair_gt
        # handler expects this. For TUM-format files supplied via --gt-poses
        # in custom mode, we use a different loader (TUM has timestamps).
        gt_loader_kind = 'tartanair'
    else:
        # Custom mode
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"ERROR: --input path not found: {input_path}")
            return 1
        if args.tag:
            seq_tag = args.tag
        else:
            # Auto-derive tag from filename (strip extension, sanitize)
            seq_tag = input_path.stem.replace(' ', '_').replace('/', '_')
            print(f"  Auto-derived seq tag: {seq_tag}")
        if args.no_gt:
            gt_poses_path = None
        elif args.gt_poses:
            gt_poses_path = Path(args.gt_poses)
            if not gt_poses_path.exists():
                print(f"ERROR: --gt-poses file not found: {gt_poses_path}")
                return 1
        else:
            gt_poses_path = None
        gt_loader_kind = 'tum'  # custom GT files are expected in TUM format

    has_gt = (gt_poses_path is not None) and (not args.no_gt)
    results_dir = Path(args.results_dir)

    # === Output hierarchy ===
    #
    # results/{seq_tag}/
    #   gt.tum                          <- shared across all frontends
    #   {frontend}/
    #     clean/                        <- default params, no corruption
    #     {corruption}/{corruption_param}/
    #     nf1500/                       <- non-default params, no corruption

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

    seq_dir = results_dir / seq_tag
    frontend_dir = seq_dir / args.frontend

    # lowe_ratio only meaningful for SIFT — don't let it show up in SuperPoint path tags
    run_parts = []
    for knob, default_val in DEFAULTS.items():
        if knob == 'lowe_ratio' and args.frontend != 'sift':
            continue
        actual = getattr(args, knob)
        if actual != default_val:
            run_parts.append(f"{SHORT_NAMES[knob]}{actual}")

    if args.corruption != 'none':
        short = CORRUPTION_SHORT.get(args.corruption, args.corruption)
        param_str = f"{corruption_param:g}"
        corruption_subdir = f"{short}{param_str}"
        if run_parts:
            run_dir = frontend_dir / args.corruption / ("_".join(run_parts) + "_" + corruption_subdir)
        else:
            run_dir = frontend_dir / args.corruption / corruption_subdir
    elif run_parts:
        run_dir = frontend_dir / "_".join(run_parts)
    else:
        run_dir = frontend_dir / "clean"

    run_dir.mkdir(parents=True, exist_ok=True)

    tag = str(run_dir.relative_to(results_dir)).replace('/', '_')
    print(f"Run tag: {tag}")
    print(f"Output dir: {run_dir}")

    # --- Ground truth (optional) ---
    gt_poses = None
    gt_tum_file = None
    if has_gt:
        # gt.tum is a per-sequence shared artifact at the FULL sequence length.
        # evo's sync.associate_trajectories handles est/gt length mismatches.
        if gt_loader_kind == 'tartanair':
            print(f"\nLoading TartanAir GT from {gt_poses_path}")
            gt_poses = load_tartanair_gt(gt_poses_path)
        else:
            print(f"\nLoading TUM GT from {gt_poses_path}")
            # User-supplied TUM file: copy in place to seq_dir/gt.tum so all
            # outputs reference one canonical GT
            from shutil import copyfile
            seq_dir.mkdir(parents=True, exist_ok=True)
            target = seq_dir / "gt.tum"
            if Path(gt_poses_path).resolve() != target.resolve():
                copyfile(gt_poses_path, target)
            with open(target) as f:
                gt_poses = ['__placeholder__' for _ in f if _.strip()]
        gt_tum_file = seq_dir / "gt.tum"
        seq_dir.mkdir(parents=True, exist_ok=True)
        if gt_loader_kind == 'tartanair':
            needs_write = True
            if gt_tum_file.exists():
                with open(gt_tum_file) as f:
                    existing_n = sum(1 for _ in f)
                if existing_n >= len(gt_poses):
                    needs_write = False
                else:
                    print(f"  Existing gt.tum has {existing_n} poses, expected {len(gt_poses)} "
                          f"— regenerating at full length")
            if needs_write:
                poses_to_tum(gt_poses, gt_tum_file)
        print(f"  {len(gt_poses)} GT poses -> {gt_tum_file}")
    else:
        print(f"\nGT poses unavailable (--no-gt or no GT file). "
              f"Skipping evo evaluation; ATE/RPE will not be reported.")

    # --- Sample frame: pick index in [0, n_total) for inline save during run_vo ---
    n_total = count_frames(input_path, args.max_frames)
    sample_idx = min(100, max(1, n_total // 2)) if n_total > 1 else None
    sample_save_path = run_dir / f"sample_f{sample_idx:04d}.png" if sample_idx is not None else None

    # --- Run VO ---
    print(f"\nRunning {args.frontend} VO on {tag}...")
    est_poses, metrics = run_vo(
        input_path,
        frontend=args.frontend,
        max_frames=args.max_frames,
        lowe_ratio=args.lowe_ratio,
        ransac_thresh=args.ransac_thresh,
        nfeatures=args.nfeatures,
        corruption=args.corruption,
        param=corruption_param,
        base_seed=args.seed,
        fx=args.fx, fy=args.fy, cx=args.cx, cy=args.cy,
        sample_frame_idx=sample_idx,
        sample_save_path=sample_save_path,
    )
    if sample_save_path is not None and sample_save_path.exists():
        print(f"  Sample frame -> {sample_save_path}")

    # --- Trajectories ---
    est_tum_file = run_dir / "est.tum"
    poses_to_tum(est_poses, est_tum_file)
    print(f"\n  {len(est_poses)} estimated poses -> {est_tum_file}")

    # --- Pipeline summary ---
    ok_count = sum(1 for m in metrics if m['status'] == 'ok')
    fail_count = len(metrics) - ok_count
    avg_inliers = float(np.mean([m['inliers'] for m in metrics
                                  if m['status'] == 'ok'])) if ok_count else 0
    avg_ratio = float(np.mean([m['inlier_ratio'] for m in metrics
                                if m['status'] == 'ok'])) if ok_count else 0

    print(f"\n  Pipeline: {ok_count} ok / {fail_count} failed frames")
    print(f"  Avg inliers (ok frames): {avg_inliers:.0f}")
    print(f"  Avg inlier ratio (ok frames): {avg_ratio:.2%}")

    # --- evo evaluation (skip if no GT) ---
    ape_stats = rpe_stats = rpe200_stats = None
    if has_gt and gt_loader_kind == 'tartanair':
        print(f"\n  Computing APE and RPE (Sim(3) alignment)...")
        try:
            ape_stats, rpe_stats, rpe200_stats, per_frame_eval = evaluate_trajectory(
                gt_tum_file, est_tum_file
            )
            print(f"\n  APE: mean={ape_stats['mean']:.4f} median={ape_stats['median']:.4f} "
                  f"rmse={ape_stats['rmse']:.4f} max={ape_stats['max']:.4f} (m)")
            print(f"  RPE-1: mean={rpe_stats['mean']:.4f} median={rpe_stats['median']:.4f} "
                  f"rmse={rpe_stats['rmse']:.4f} max={rpe_stats['max']:.4f} (m)")
            if rpe200_stats is not None:
                print(f"  RPE-200: mean={rpe200_stats['mean']:.4f} "
                      f"rmse={rpe200_stats['rmse']:.4f} max={rpe200_stats['max']:.4f} (m)")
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
    elif has_gt:
        print(f"\n  GT format is TUM (custom mode); evo evaluation supported "
              f"if timestamps align with frame indices.")
        try:
            ape_stats, rpe_stats, rpe200_stats, per_frame_eval = evaluate_trajectory(
                gt_tum_file, est_tum_file
            )
            print(f"  APE: mean={ape_stats['mean']:.4f}  RPE-1: mean={rpe_stats['mean']:.4f}")
            eval_lookup = {e['frame']: e for e in per_frame_eval}
            for m in metrics:
                f = m['frame']
                if f in eval_lookup:
                    m['ape'] = eval_lookup[f]['ape']
                    m['rpe'] = eval_lookup[f]['rpe']
        except Exception as e:
            print(f"  WARNING: evo evaluation failed: {e}")
    else:
        print(f"\n  Skipping evo evaluation (no GT).")

    # --- GT translation per frame (TartanAir mode only — needs raw poses) ---
    if has_gt and gt_loader_kind == 'tartanair' and isinstance(gt_poses, list) and gt_poses and isinstance(gt_poses[0], np.ndarray):
        for m in metrics:
            f = m['frame']
            if f < len(gt_poses) and f >= 1:
                t_curr = gt_poses[f][:3, 3]
                t_prev = gt_poses[f - 1][:3, 3]
                m['gt_translation'] = float(np.linalg.norm(t_curr - t_prev))
            else:
                m['gt_translation'] = None
    else:
        for m in metrics:
            m['gt_translation'] = None

    # --- Save per-frame metrics ---
    metrics_file = run_dir / "metrics.csv"
    save_metrics(metrics, metrics_file)
    print(f"\n  Per-frame metrics -> {metrics_file}")

    # --- Keypoint stats ---
    kp_counts = [m['kp_curr'] for m in metrics]
    kp_stats = {
        'mean': round(float(np.mean(kp_counts)), 1),
        'median': round(float(np.median(kp_counts)), 1),
        'min': int(np.min(kp_counts)),
        'max': int(np.max(kp_counts)),
    }

    # --- RPE-ok (ok frames only) ---
    rpe_ok_stats = None
    ok_rpes = [m['rpe'] for m in metrics
               if m['status'] == 'ok' and m.get('rpe') is not None]
    if ok_rpes:
        arr = np.array(ok_rpes)
        rpe_ok_stats = {
            'mean': round(float(arr.mean()), 6),
            'median': round(float(np.median(arr)), 6),
            'rmse': round(float(np.sqrt((arr**2).mean())), 6),
            'std': round(float(arr.std()), 6),
            'min': round(float(arr.min()), 6),
            'max': round(float(arr.max()), 6),
            'n_frames': len(ok_rpes),
            '_note': 'RPE-1 computed only on frames with status=ok; '
                     'avoids held-pose zeros contaminating the mean',
        }
        print(f"  RPE-1 ok-only (n={len(ok_rpes)}): mean={rpe_ok_stats['mean']:.4f} "
              f"median={rpe_ok_stats['median']:.4f} rmse={rpe_ok_stats['rmse']:.4f}")

    # --- Match entropy aggregate (both frontends) ---
    entropy_stats = None
    ok_entropies = [m.get('match_entropy_4x4') for m in metrics
                    if m['status'] == 'ok' and m.get('match_entropy_4x4') is not None]
    if ok_entropies:
        arr = np.array(ok_entropies)
        entropy_stats = {
            'mean': round(float(arr.mean()), 6),
            'median': round(float(np.median(arr)), 6),
            'min': round(float(arr.min()), 6),
            'max': round(float(arr.max()), 6),
            'n_frames': len(ok_entropies),
            '_note': 'spatial Shannon entropy of matched keypoints on 4x4 grid, '
                     'normalized by log(16). 1.0 = uniform spread, 0.0 = single cell.',
        }

    # --- LightGlue signal aggregates (SuperPoint runs only) ---
    lg_aggregates = None
    if args.frontend == 'superpoint':
        ok_metrics = [m for m in metrics if m['status'] == 'ok']
        if ok_metrics:
            def _agg(key):
                vals = [m.get(key) for m in ok_metrics if m.get(key) is not None]
                return round(float(np.mean(vals)), 6) if vals else None
            # stop-layer histogram across ok frames
            stop_values = [int(m.get('lg_stop', -1)) for m in ok_metrics]
            stop_hist = {}
            for s in stop_values:
                stop_hist[s] = stop_hist.get(s, 0) + 1
            lg_aggregates = {
                'n_ok_frames': len(ok_metrics),
                'score_mean_avg': _agg('lg_score_mean'),
                'score_median_avg': _agg('lg_score_median'),
                'score_p25_avg': _agg('lg_score_p25'),
                'frac_matched0_avg': _agg('lg_frac_matched0'),
                'match0_mean_avg': _agg('lg_match0_mean'),
                'stop_mean': _agg('lg_stop'),
                'stop_hist': dict(sorted(stop_hist.items())),
                'prune0_mean_avg': _agg('lg_prune0_mean'),
                'infer_ms_avg': _agg('lg_infer_ms'),
            }
            print(f"  LightGlue agg (ok-only, n={len(ok_metrics)}): "
                  f"score_mean_avg={lg_aggregates['score_mean_avg']}, "
                  f"stop_mean={lg_aggregates['stop_mean']}, "
                  f"stop_hist={lg_aggregates['stop_hist']}")

    # --- Pose temporal consistency aggregates ---
    pose_temporal_stats = None
    ok_R_dev = [m.get('pose_R_dev_deg') for m in metrics
                if m['status'] == 'ok' and m.get('pose_R_dev_deg', -1) >= 0]
    ok_t_dev = [m.get('pose_t_dev_deg') for m in metrics
                if m['status'] == 'ok' and m.get('pose_t_dev_deg', -1) >= 0]
    ok_R_ang = [m.get('pose_R_angle_deg') for m in metrics
                if m['status'] == 'ok' and m.get('pose_R_angle_deg', -1) >= 0]
    if ok_R_dev:
        pose_temporal_stats = {
            'n_frames_with_signal': len(ok_R_dev),
            'R_angle_mean_deg': round(float(np.mean(ok_R_ang)), 4),
            'R_dev_mean_deg':   round(float(np.mean(ok_R_dev)), 4),
            'R_dev_p95_deg':    round(float(np.percentile(ok_R_dev, 95)), 4),
            't_dev_mean_deg':   round(float(np.mean(ok_t_dev)), 4),
            't_dev_p95_deg':    round(float(np.percentile(ok_t_dev, 95)), 4),
            '_note': 'rolling-buffer (K=5) deviation of current relative pose from '
                     'recent history. R_angle is axis-angle magnitude; t_dev is angle '
                     'between current and median translation direction (degrees).',
        }
        print(f"  Pose temporal (ok n={len(ok_R_dev)}): "
              f"R_dev mean={pose_temporal_stats['R_dev_mean_deg']:.2f}deg "
              f"t_dev mean={pose_temporal_stats['t_dev_mean_deg']:.2f}deg")

    # --- Summary JSON ---
    summary = {
        'sequence': {
            'tag': seq_tag,
            'env': args.env,
            'difficulty': args.difficulty,
            'seq': args.seq,
            'input_path': str(input_path),
            'input_kind': 'directory' if Path(input_path).is_dir() else 'video',
            'n_frames': len(est_poses),
            'has_gt': has_gt,
        },
        'intrinsics': {
            'fx': args.fx, 'fy': args.fy, 'cx': args.cx, 'cy': args.cy,
            '_note': ('TartanAir defaults (fx=fy=320, cx=320, cy=240) for 640x480; '
                      'override with --fx --fy --cx --cy for custom inputs.'),
        },
        'frontend': args.frontend,
        'parameters': {
            'nfeatures': args.nfeatures,
            'lowe_ratio': args.lowe_ratio,
            'ransac_thresh': args.ransac_thresh,
        },
        'degradation': {
            'corruption': args.corruption,
            'param': corruption_param,
            'severity': args.severity,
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
    if args.frontend == 'superpoint':
        summary['lightglue_config'] = {
            'depth_confidence': 0.95,
            'width_confidence': 0.99,
            'filter_threshold': 0.1,
            'n_layers': 9,
            'weights': 'superpoint_lightglue',
            '_note': 'default LightGlue matcher config (adaptive depth and width active)',
        }
        if lg_aggregates is not None:
            summary['lightglue_aggregates'] = lg_aggregates
    if ape_stats is not None:
        summary['ape'] = {k: round(v, 6) for k, v in ape_stats.items()}
        summary['rpe'] = {k: round(v, 6) for k, v in rpe_stats.items()}
    if rpe_ok_stats is not None:
        summary['rpe_ok'] = rpe_ok_stats
    if entropy_stats is not None:
        summary['match_entropy'] = entropy_stats
    if pose_temporal_stats is not None:
        summary['pose_temporal'] = pose_temporal_stats
    if rpe200_stats is not None:
        summary['rpe200'] = {k: round(v, 6) for k, v in rpe200_stats.items()}
        summary['rpe200']['_note'] = ("per-200-frame translational drift in meters; "
                                       "see TartanAir paper (Wang 2020)")

    summary_file = run_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary -> {summary_file}")

    return 0


if __name__ == "__main__":
    exit(main())
