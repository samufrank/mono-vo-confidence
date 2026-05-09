#!/usr/bin/env python3
"""
generate_qualitative_figures.py — Produce figures requested by professor:

1. Pipeline intermediate products (Figure 1 enhancement):
   Raw frame → keypoints → matches → inliers shown visually

2. Confidence signal comparison across scenes:
   Side-by-side frames from NORMAL vs DEGRADED with signal annotations

Usage:
  python scripts/generate_qualitative_figures.py \
    --frames-dir data/iphone/seq3_skip3 \
    --metrics results/iphone_seq3_skip3/superpoint/clean/detector_metrics.csv \
    --output-dir analysis/qualitative_figures
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch


def load_frame(frames_dir, frame_idx):
    """Load a frame image. frame_idx is 1-indexed (matching metrics.csv)."""
    # metrics.csv frame column is 1-indexed; image files are 1-indexed
    path = Path(frames_dir) / f"frame_{frame_idx:05d}.png"
    if not path.exists():
        # Try 0-indexed
        path = Path(frames_dir) / f"frame_{frame_idx - 1:05d}.png"
    if not path.exists():
        raise FileNotFoundError(f"Frame {frame_idx} not found at {path}")
    img = cv2.imread(str(path))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detect_keypoints_sp(img, max_kp=2000):
    """Run SuperPoint on an image. Returns keypoints as (N, 2) array."""
    try:
        from lightglue import SuperPoint
        device = "cuda" if torch.cuda.is_available() else "cpu"
        extractor = SuperPoint(max_num_keypoints=max_kp).eval().to(device)
        img_tensor = torch.from_numpy(
            cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ).float().unsqueeze(0).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            pred = extractor.extract(img_tensor)
        kps = pred["keypoints"][0].cpu().numpy()
        return kps
    except Exception as e:
        print(f"  [WARN] SuperPoint extraction failed: {e}")
        return None


def match_frames_sp(img1, img2, max_kp=2000):
    """Run SuperPoint + LightGlue on a frame pair.

    Returns: kps0, kps1, matches (indices), scores
    """
    try:
        from lightglue import SuperPoint, LightGlue
        device = "cuda" if torch.cuda.is_available() else "cpu"
        extractor = SuperPoint(max_num_keypoints=max_kp).eval().to(device)
        matcher = LightGlue(features="superpoint").eval().to(device)

        def to_tensor(img):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            return torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 255.0

        t0 = to_tensor(img1).to(device)
        t1 = to_tensor(img2).to(device)

        with torch.no_grad():
            feats0 = extractor.extract(t0)
            feats1 = extractor.extract(t1)
            result = matcher({"image0": feats0, "image1": feats1})

        kps0 = feats0["keypoints"][0].cpu().numpy()
        kps1 = feats1["keypoints"][0].cpu().numpy()
        matches = result["matches"][0].cpu().numpy()  # (N, 2) or (M,)
        scores = result["scores"][0].cpu().numpy() if "scores" in result else None

        return kps0, kps1, matches, scores
    except Exception as e:
        print(f"  [WARN] Matching failed: {e}")
        return None, None, None, None


def draw_keypoints(img, kps, color=(0, 255, 0), radius=2):
    """Draw keypoints on image."""
    vis = img.copy()
    for x, y in kps:
        cv2.circle(vis, (int(x), int(y)), radius, color, -1)
    return vis


def draw_matches(img0, img1, kps0, kps1, matches, max_draw=200,
                 color_good=(0, 255, 0), color_bad=(255, 0, 0)):
    """Draw matches side-by-side."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:] = img1

    # Draw subset of matches
    valid = matches[matches[:, 1] >= 0] if matches.ndim == 2 else None
    if valid is None or len(valid) == 0:
        return canvas

    step = max(1, len(valid) // max_draw)
    for i in range(0, len(valid), step):
        idx0, idx1 = valid[i]
        pt0 = (int(kps0[idx0, 0]), int(kps0[idx0, 1]))
        pt1 = (int(kps1[idx1, 0]) + w0, int(kps1[idx1, 1]))
        cv2.line(canvas, pt0, pt1, color_good, 1, cv2.LINE_AA)

    return canvas


def figure_pipeline_intermediates(frames_dir, frame_a, frame_b, output_path):
    """Figure 1 enhancement: pipeline intermediate products.

    Shows: raw frame → keypoints → matches between frame pair
    """
    print(f"  Generating pipeline intermediates figure (frames {frame_a}, {frame_b})...")
    img_a = load_frame(frames_dir, frame_a)
    img_b = load_frame(frames_dir, frame_b)

    # Detect and match
    kps0, kps1, matches, scores = match_frames_sp(img_a, img_b)
    if kps0 is None:
        print("  [ERROR] Could not run SuperPoint/LightGlue")
        return

    # Draw intermediates
    img_kp = draw_keypoints(img_a, kps0, color=(0, 255, 0), radius=3)

    # Match visualization
    img_matches = draw_matches(img_a, img_b, kps0, kps1, matches, max_draw=150)

    # Build figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    axes[0].imshow(img_a)
    axes[0].set_title(f"(a) Raw input frame {frame_a}", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(img_kp)
    axes[1].set_title(f"(b) SuperPoint keypoints ({len(kps0)} detected)", fontsize=11)
    axes[1].axis("off")

    # For matches panel, show the side-by-side
    n_valid = int(np.sum(matches[:, 1] >= 0)) if matches.ndim == 2 else 0
    axes[2].imshow(img_matches)
    axes[2].set_title(f"(c) LightGlue matches ({n_valid} matches)", fontsize=11)
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def figure_confidence_comparison(frames_dir, metrics_csv, frame_normal,
                                  frame_degraded, output_path):
    """Professor's request: different scenes with differing confidence signals.

    Side-by-side: NORMAL frame vs DEGRADED frame, each with:
    - The actual camera image
    - Keypoints overlaid
    - Signal values annotated
    - Detector state labeled
    """
    print(f"  Generating confidence comparison figure "
          f"(frames {frame_normal} vs {frame_degraded})...")

    df = pd.read_csv(metrics_csv)
    img_norm = load_frame(frames_dir, frame_normal)
    img_deg = load_frame(frames_dir, frame_degraded)

    # Get metrics rows
    row_norm = df[df["frame"] == frame_normal].iloc[0]
    row_deg = df[df["frame"] == frame_degraded].iloc[0]

    # Detect keypoints for visualization
    kps_norm = detect_keypoints_sp(img_norm)
    kps_deg = detect_keypoints_sp(img_deg)

    # Draw keypoints
    if kps_norm is not None:
        img_norm_kp = draw_keypoints(img_norm, kps_norm, color=(0, 255, 0), radius=2)
    else:
        img_norm_kp = img_norm

    if kps_deg is not None:
        img_deg_kp = draw_keypoints(img_deg, kps_deg, color=(0, 255, 0), radius=2)
    else:
        img_deg_kp = img_deg

    # Build figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def annotate_panel(ax, img, row, title, state_color):
        ax.imshow(img)
        ax.set_title(title, fontsize=13, fontweight="bold", color=state_color)
        ax.axis("off")

        # Signal annotations
        w_tdev = row.get("windowed_t_dev", float("nan"))
        lgfm = row.get("lg_frac_matched0", float("nan"))
        matches = int(row["matches"])
        inlier_r = row["inlier_ratio"]
        status = row["status"]
        det = "DEGRADED" if row["detector_state"] == 1 else "NORMAL"

        text = (f"Detector: {det}\n"
                f"Status: {status}\n"
                f"windowed_t_dev: {w_tdev:.1f}°\n"
                f"matches: {matches}\n"
                f"lg_frac_matched: {lgfm:.3f}\n"
                f"inlier_ratio: {inlier_r:.3f}")

        ax.text(0.02, 0.02, text, transform=ax.transAxes,
                fontsize=9, fontfamily="monospace",
                verticalalignment="bottom",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          alpha=0.85, edgecolor=state_color, linewidth=2))

    annotate_panel(axes[0], img_norm_kp, row_norm,
                   f"Frame {frame_normal} — NORMAL", "#2ca02c")
    annotate_panel(axes[1], img_deg_kp, row_deg,
                   f"Frame {frame_degraded} — DEGRADED", "#d62728")

    # Add a centered caption
    fig.text(0.5, 0.01,
             "Match quality is similar in both frames (high lgfm, high matches). "
             "The detector distinguishes them via pose temporal consistency "
             "(windowed_t_dev),\nwhich captures geometric degeneracy from "
             "near-zero-translation camera motion during rotation.",
             ha="center", fontsize=9, style="italic")

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def figure_signal_trace(metrics_csv, output_path):
    """Signal trace over time with detector state highlighted.

    Shows windowed_t_dev, lgfm, matches, and detector_state on aligned axes.
    DEGRADED regions shaded red.
    """
    print(f"  Generating signal trace figure...")
    df = pd.read_csv(metrics_csv)
    frames = df["frame"].values

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)

    # Shade DEGRADED regions
    for ax in axes:
        in_deg = False
        start = None
        for i in range(len(df)):
            if df["detector_state"].iloc[i] == 1 and not in_deg:
                start = frames[i]
                in_deg = True
            elif df["detector_state"].iloc[i] == 0 and in_deg:
                ax.axvspan(start, frames[i], alpha=0.15, color="red")
                in_deg = False
        if in_deg:
            ax.axvspan(start, frames[-1], alpha=0.15, color="red")

    # Plot signals
    axes[0].plot(frames, df["windowed_t_dev"], color="#1f77b4", linewidth=0.8)
    axes[0].axhline(y=70.7, color="red", linestyle="--", linewidth=0.8,
                     label="A_t (entry)")
    axes[0].axhline(y=25.4, color="orange", linestyle="--", linewidth=0.8,
                     label="B_t (exit)")
    axes[0].set_ylabel("windowed\nt_dev (°)", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_ylim(bottom=0)

    if "lg_frac_matched0" in df.columns:
        axes[1].plot(frames, df["lg_frac_matched0"], color="#2ca02c",
                     linewidth=0.8)
        axes[1].set_ylabel("lg_frac\nmatched", fontsize=9)
        axes[1].set_ylim(0, 1)
    else:
        axes[1].set_visible(False)

    axes[2].plot(frames, df["matches"], color="#ff7f0e", linewidth=0.8)
    axes[2].set_ylabel("matches", fontsize=9)

    axes[3].plot(frames, df["inlier_ratio"], color="#9467bd", linewidth=0.8)
    axes[3].set_ylabel("inlier\nratio", fontsize=9)
    axes[3].set_ylim(0, 1)
    axes[3].set_xlabel("Frame", fontsize=10)

    # Add status markers on top panel
    fail_frames = df[df["status"] != "ok"]["frame"]
    fail_tdev = df[df["status"] != "ok"]["windowed_t_dev"]
    axes[0].scatter(fail_frames, fail_tdev, color="red", s=10, zorder=5,
                    label="pipeline failure", marker="x")
    axes[0].legend(fontsize=7, loc="upper right")

    fig.suptitle("Confidence signals and detector state — iPhone seq3 (skip=3)",
                 fontsize=12)

    # Add legend for shading
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="red", alpha=0.15,
                            label="DEGRADED state")]
    axes[0].legend(handles=axes[0].get_legend_handles_labels()[1] + [legend_elements[0]],
                   labels=axes[0].get_legend_handles_labels()[0] + ["DEGRADED"],
                   fontsize=7, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate qualitative figures for paper")
    parser.add_argument("--frames-dir", required=True,
                        help="Directory of extracted frames")
    parser.add_argument("--metrics", required=True,
                        help="Path to detector_metrics.csv")
    parser.add_argument("--output-dir", default="analysis/qualitative_figures")
    parser.add_argument("--frame-normal", type=int, default=100,
                        help="Frame index for NORMAL example")
    parser.add_argument("--frame-degraded", type=int, default=250,
                        help="Frame index for DEGRADED example")
    parser.add_argument("--frame-pair", type=int, nargs=2, default=[100, 101],
                        help="Consecutive frame pair for pipeline intermediates")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Pipeline intermediates
    figure_pipeline_intermediates(
        args.frames_dir, args.frame_pair[0], args.frame_pair[1],
        out_dir / "pipeline_intermediates.png"
    )

    # Figure 2: Confidence signal comparison (NORMAL vs DEGRADED)
    figure_confidence_comparison(
        args.frames_dir, args.metrics,
        args.frame_normal, args.frame_degraded,
        out_dir / "confidence_comparison.png"
    )

    # Figure 3: Signal trace with detector state
    figure_signal_trace(
        args.metrics,
        out_dir / "signal_trace.png"
    )

    print(f"\n  All figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
