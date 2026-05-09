#!/usr/bin/env python3
"""
compare_detection_quality.py — Approach 1 vs Approach 2 detection quality analysis.

Quantifies the LightGlue signal contribution to failure detection by comparing
detection precision, recall, and coverage between:
  Approach 1: two-trigger (pose_t_dev + LG matchability)
  Approach 2: single-trigger (pose_t_dev only)

Broken down by corruption type, severity level, environment, and failure type.
This is the paper's key claim for LightGlue signals.

Usage:
  python scripts/compare_detection_quality.py \
    --ap1 analysis/detector_sweep_superpoint_approach1_attenuate_a0.5/sweep_summary.csv \
    --ap2 analysis/detector_sweep_superpoint_approach2_attenuate_a0.5/sweep_summary.csv \
    --output-dir analysis/lg_contribution
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def extract_severity(param):
    m = re.search(r'[\d.]+', param)
    return float(m.group()) if m else 0.0


def load_and_merge(ap1_csv, ap2_csv):
    """Load both sweep CSVs and merge on (env, corruption, param)."""
    ap1 = pd.read_csv(ap1_csv)
    ap2 = pd.read_csv(ap2_csv)

    # Add severity
    ap1["severity"] = ap1["param"].apply(extract_severity)
    ap2["severity"] = ap2["param"].apply(extract_severity)

    # Merge
    merge_keys = ["env", "corruption", "param", "severity", "n_frames", "n_failed"]
    df = ap1[merge_keys + ["n_flagged", "precision", "recall", "tp", "fp", "fn", "tn",
                            "ate_before_mean", "ate_after_mean", "ate_delta_mean"]].merge(
        ap2[merge_keys + ["n_flagged", "precision", "recall", "tp", "fp", "fn", "tn",
                           "ate_after_mean", "ate_delta_mean"]],
        on=merge_keys[:4],
        suffixes=("_ap1", "_ap2"),
        how="inner"
    )

    # Compute deltas
    df["recall_delta"] = df["recall_ap1"] - df["recall_ap2"]
    df["precision_delta"] = df["precision_ap1"] - df["precision_ap2"]
    df["flagged_delta"] = df["n_flagged_ap1"] - df["n_flagged_ap2"]
    df["failure_rate"] = df["n_failed_ap1"] / df["n_frames_ap1"]

    return df


def print_overall(df):
    """Overall summary."""
    print(f"\n{'='*72}")
    print("LIGHTGLUE CONTRIBUTION TO DETECTION QUALITY")
    print(f"{'='*72}")
    print(f"Runs compared: {len(df)}")
    print(f"\n--- Overall ---")
    print(f"  Approach 1 (pose_t_dev + LG):  recall={df['recall_ap1'].mean():.3f}  "
          f"precision={df['precision_ap1'].mean():.3f}  "
          f"flagged={df['n_flagged_ap1'].sum()}")
    print(f"  Approach 2 (pose_t_dev only):  recall={df['recall_ap2'].mean():.3f}  "
          f"precision={df['precision_ap2'].mean():.3f}  "
          f"flagged={df['n_flagged_ap2'].sum()}")
    print(f"  Delta (Ap1 - Ap2):             recall={df['recall_delta'].mean():+.3f}  "
          f"precision={df['precision_delta'].mean():+.3f}  "
          f"flagged={df['flagged_delta'].sum():+d}")


def print_by_corruption(df):
    """Breakdown by corruption type."""
    print(f"\n--- By corruption type ---")
    for corruption in sorted(df["corruption"].unique()):
        sub = df[df["corruption"] == corruption]
        print(f"\n  [{corruption}] — {len(sub)} runs")
        print(f"    Ap1: recall={sub['recall_ap1'].mean():.3f}  "
              f"precision={sub['precision_ap1'].mean():.3f}  "
              f"flagged={sub['n_flagged_ap1'].sum()}")
        print(f"    Ap2: recall={sub['recall_ap2'].mean():.3f}  "
              f"precision={sub['precision_ap2'].mean():.3f}  "
              f"flagged={sub['n_flagged_ap2'].sum()}")
        rd = sub['recall_delta'].mean()
        pd_ = sub['precision_delta'].mean()
        print(f"    Δ:   recall={rd:+.3f}  precision={pd_:+.3f}")

        # Flag whether trigger 2 contributes
        if abs(rd) < 0.001 and abs(pd_) < 0.001:
            print(f"    → Trigger 2 inactive (LG signals not relevant for this corruption)")
        elif rd > 0.01:
            print(f"    → Trigger 2 adds {rd*100:+.1f}pp recall "
                  f"({'with' if pd_ >= 0 else 'at cost of'} "
                  f"{abs(pd_)*100:.1f}pp precision)")


def print_by_corruption_severity(df):
    """Per-severity recall comparison by corruption."""
    print(f"\n--- Recall by corruption × severity ---")
    for corruption in sorted(df["corruption"].unique()):
        sub = df[df["corruption"] == corruption].sort_values("severity")
        rd_mean = sub["recall_delta"].mean()
        if abs(rd_mean) < 0.001:
            print(f"\n  [{corruption}] — identical (trigger 2 inactive), skipping detail")
            continue

        print(f"\n  [{corruption}]")
        print(f"  {'severity':>8} {'fail_rate':>9} {'recall_ap1':>10} {'recall_ap2':>10} "
              f"{'Δ recall':>9} {'flagged_ap1':>11} {'flagged_ap2':>11}")

        # Group by severity across environments
        for sev in sorted(sub["severity"].unique()):
            ss = sub[sub["severity"] == sev]
            fr = ss["failure_rate"].mean()
            r1 = ss["recall_ap1"].mean()
            r2 = ss["recall_ap2"].mean()
            f1 = ss["n_flagged_ap1"].sum()
            f2 = ss["n_flagged_ap2"].sum()
            dr = r1 - r2
            marker = " ←" if abs(dr) > 0.05 else ""
            print(f"  {sev:>8.2f} {fr:>9.1%} {r1:>10.3f} {r2:>10.3f} "
                  f"{dr:>+9.3f} {f1:>11d} {f2:>11d}{marker}")


def print_by_environment(df):
    """Per-environment breakdown."""
    print(f"\n--- By environment (noise only) ---")
    noise = df[df["corruption"] == "gaussian_noise"]
    for env in sorted(noise["env"].unique()):
        sub = noise[noise["env"] == env]
        r1 = sub["recall_ap1"].mean()
        r2 = sub["recall_ap2"].mean()
        p1 = sub["precision_ap1"].mean()
        p2 = sub["precision_ap2"].mean()
        env_short = env.replace("_Easy_", " E ").replace("_Hard_", " H ")
        print(f"  {env_short:>30}: Ap1 recall={r1:.3f} vs Ap2 recall={r2:.3f}  "
              f"Δ={r1-r2:+.3f}  |  precision Ap1={p1:.3f} vs Ap2={p2:.3f}")


def print_ate_comparison(df):
    """ATE comparison by corruption to show detection ≠ ATE."""
    print(f"\n--- ATE delta comparison (detection improvement ≠ ATE improvement) ---")
    for corruption in sorted(df["corruption"].unique()):
        sub = df[df["corruption"] == corruption]
        ate1 = sub["ate_delta_mean_ap1"].mean()
        ate2 = sub["ate_delta_mean_ap2"].mean()
        rd = sub["recall_delta"].mean()
        print(f"  {corruption:>20}: Δ recall={rd:+.3f}  |  "
              f"Ap1 ATE Δ={ate1:+.3f}m  Ap2 ATE Δ={ate2:+.3f}m  "
              f"ATE diff={ate1-ate2:+.3f}m")


def plot_recall_by_severity(df, output_dir):
    """Plot recall curves for Approach 1 vs 2 by severity, per corruption."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, corruption in zip(axes, ["gaussian_noise", "gaussian_blur", "brightness"]):
        sub = df[df["corruption"] == corruption]
        if len(sub) == 0:
            ax.set_visible(False)
            continue

        # Average across environments at each severity
        grouped = sub.groupby("severity").agg({
            "recall_ap1": "mean",
            "recall_ap2": "mean",
            "failure_rate": "mean"
        }).reset_index()

        ax.plot(grouped["severity"], grouped["recall_ap1"],
                "o-", color="#1f77b4", label="Approach 1 (+ LG signals)", linewidth=2)
        ax.plot(grouped["severity"], grouped["recall_ap2"],
                "s--", color="#ff7f0e", label="Approach 2 (geometric only)", linewidth=2)

        # Shade the gap
        ax.fill_between(grouped["severity"],
                         grouped["recall_ap1"], grouped["recall_ap2"],
                         alpha=0.15, color="#1f77b4",
                         where=grouped["recall_ap1"] > grouped["recall_ap2"])

        ax.set_xlabel("Severity", fontsize=11)
        ax.set_ylabel("Detection Recall", fontsize=11)
        ax.set_title(corruption.replace("_", " ").title(), fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)

        # Add secondary axis for failure rate
        ax2 = ax.twinx()
        ax2.bar(grouped["severity"], grouped["failure_rate"],
                width=grouped["severity"].diff().median() * 0.3 if len(grouped) > 1 else 0.02,
                alpha=0.15, color="gray", label="failure rate")
        ax2.set_ylabel("Failure rate", fontsize=9, color="gray")
        ax2.set_ylim(0, 1.05)
        ax2.tick_params(axis="y", colors="gray")

    plt.suptitle("Detection Recall: Approach 1 (+ LightGlue) vs Approach 2 (geometric only)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = output_dir / "recall_by_severity.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {out}")


def plot_recall_delta_bar(df, output_dir):
    """Bar chart of recall delta (Ap1 - Ap2) by corruption type."""
    fig, ax = plt.subplots(figsize=(8, 5))

    corruptions = sorted(df["corruption"].unique())
    deltas = []
    colors = []
    for c in corruptions:
        sub = df[df["corruption"] == c]
        d = sub["recall_delta"].mean()
        deltas.append(d)
        colors.append("#1f77b4" if d > 0.005 else "#cccccc")

    bars = ax.bar(range(len(corruptions)), [d * 100 for d in deltas],
                  color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(corruptions)))
    ax.set_xticklabels([c.replace("_", "\n") for c in corruptions], fontsize=10)
    ax.set_ylabel("Recall improvement (Ap1 − Ap2, pp)", fontsize=11)
    ax.set_title("LightGlue Signal Contribution to Detection Recall", fontsize=12)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)

    # Annotate
    for bar, d in zip(bars, deltas):
        if abs(d) > 0.005:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"+{d*100:.1f}pp", ha="center", fontsize=10, fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, 0.5,
                    "identical", ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    out = output_dir / "recall_delta_by_corruption.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare Approach 1 vs 2 detection quality (LG contribution)")
    parser.add_argument("--ap1", required=True, help="Approach 1 sweep CSV")
    parser.add_argument("--ap2", required=True, help="Approach 2 sweep CSV")
    parser.add_argument("--output-dir", default="analysis/lg_contribution")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_merge(args.ap1, args.ap2)

    # Print analysis
    print_overall(df)
    print_by_corruption(df)
    print_by_corruption_severity(df)
    print_by_environment(df)
    print_ate_comparison(df)

    # Generate figures
    plot_recall_by_severity(df, output_dir)
    plot_recall_delta_bar(df, output_dir)

    # Save merged data
    out_csv = output_dir / "ap1_vs_ap2_merged.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved merged data: {out_csv}")

    print(f"\n{'='*72}")


if __name__ == "__main__":
    main()
