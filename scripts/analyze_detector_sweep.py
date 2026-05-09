#!/usr/bin/env python3
"""
analyze_detector_sweep.py — Breakdown of detector sweep results.

Reads sweep_summary.csv files from analysis/detector_sweep_*/ and produces
per-environment, per-corruption, and per-severity breakdowns.

Usage:
  python scripts/analyze_detector_sweep.py
  python scripts/analyze_detector_sweep.py --sweep_dir analysis/detector_sweep_superpoint_approach1_attenuate
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def extract_severity(param):
    """Extract numeric severity from param string like 'blur2.5' or 'noise0.18'."""
    m = re.search(r'[\d.]+', param)
    return float(m.group()) if m else 0.0


def print_section(title, df):
    """Print a summary section for a subset of runs."""
    n = len(df)
    if n == 0:
        print(f"  (no runs)")
        return

    has_ate = "ate_delta_mean" in df.columns and df["ate_delta_mean"].notna().any()

    improved = (df["ate_delta_mean"] < 0).sum() if has_ate else 0
    worsened = (df["ate_delta_mean"] > 0).sum() if has_ate else 0
    unchanged = n - improved - worsened if has_ate else n

    print(f"  Runs: {n}  |  improved: {improved}  |  worsened: {worsened}  |  unchanged: {unchanged}")

    if has_ate:
        valid = df["ate_delta_mean"].dropna()
        print(f"  ATE delta: mean={valid.mean():+.4f}m, median={valid.median():+.4f}m")
        if "ate_before_mean" in df.columns:
            before = df["ate_before_mean"].dropna()
            after = df["ate_after_mean"].dropna()
            if len(before) > 0:
                pct = 100 * valid.mean() / before.mean()
                print(f"  ATE before: mean={before.mean():.3f}m → after: mean={after.mean():.3f}m ({pct:+.1f}%)")

    # Detection quality
    if "precision" in df.columns:
        print(f"  Detection: precision={df['precision'].mean():.3f}, recall={df['recall'].mean():.3f}")
    if "n_flagged" in df.columns and "n_frames" in df.columns:
        frac = df["n_flagged"].sum() / df["n_frames"].sum()
        print(f"  Flagged: {df['n_flagged'].sum()}/{df['n_frames'].sum()} ({100*frac:.1f}%)")


def analyze_sweep(sweep_dir):
    """Full breakdown of a sweep."""
    csv_path = sweep_dir / "sweep_summary.csv"
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    print(f"\n{'='*72}")
    print(f"SWEEP ANALYSIS: {sweep_dir.name}")
    print(f"{'='*72}")
    print(f"Total runs: {len(df)}")

    # Add severity column
    df["severity"] = df["param"].apply(extract_severity)

    # --- Overall ---
    print(f"\n--- Overall ---")
    print_section("All", df)

    # --- Per environment ---
    print(f"\n--- Per environment ---")
    for env in sorted(df["env"].unique()):
        sub = df[df["env"] == env]
        print(f"\n  [{env}]")
        print_section(env, sub)

        # Best and worst runs
        if "ate_delta_mean" in sub.columns and sub["ate_delta_mean"].notna().any():
            best = sub.loc[sub["ate_delta_mean"].idxmin()]
            worst = sub.loc[sub["ate_delta_mean"].idxmax()]
            print(f"    Best:  {best['corruption']}/{best['param']} "
                  f"Δ={best['ate_delta_mean']:+.3f}m "
                  f"(prec={best['precision']:.2f}, rec={best['recall']:.2f})")
            print(f"    Worst: {worst['corruption']}/{worst['param']} "
                  f"Δ={worst['ate_delta_mean']:+.3f}m "
                  f"(prec={worst['precision']:.2f}, rec={worst['recall']:.2f})")

    # --- Per corruption type ---
    print(f"\n--- Per corruption type ---")
    for corruption in sorted(df["corruption"].unique()):
        sub = df[df["corruption"] == corruption]
        print(f"\n  [{corruption}]")
        print_section(corruption, sub)

    # --- Per corruption type × environment ---
    print(f"\n--- Per corruption × environment ---")
    for corruption in sorted(df["corruption"].unique()):
        for env in sorted(df["env"].unique()):
            sub = df[(df["corruption"] == corruption) & (df["env"] == env)]
            if len(sub) == 0:
                continue
            env_short = env.split("_")[0]
            print(f"\n  [{corruption} × {env_short}]")
            print_section(f"{corruption}_{env}", sub)

    # --- Severity curve (per corruption) ---
    print(f"\n--- ATE delta vs severity ---")
    for corruption in sorted(df["corruption"].unique()):
        sub = df[df["corruption"] == corruption].sort_values("severity")
        if "ate_delta_mean" not in sub.columns:
            continue
        print(f"\n  [{corruption}]")
        print(f"  {'param':>12} {'severity':>8} {'ATE_before':>10} {'ATE_after':>10} "
              f"{'delta':>8} {'pct':>6} {'prec':>5} {'rec':>5} {'flagged':>8}")
        for _, row in sub.iterrows():
            before = row.get("ate_before_mean", np.nan)
            after = row.get("ate_after_mean", np.nan)
            delta = row.get("ate_delta_mean", np.nan)
            pct = row.get("ate_pct_change", np.nan)
            before_s = f"{before:.3f}" if not np.isnan(before) else "?"
            after_s = f"{after:.3f}" if not np.isnan(after) else "?"
            delta_s = f"{delta:+.3f}" if not np.isnan(delta) else "?"
            pct_s = f"{pct:+.1f}%" if not np.isnan(pct) else "?"
            env_short = row["env"].split("_")[0][:4]
            print(f"  {row['param']:>12} {row['severity']:>8.2f} {before_s:>10} {after_s:>10} "
                  f"{delta_s:>8} {pct_s:>6} {row['precision']:>5.2f} {row['recall']:>5.2f} "
                  f"{row['n_flagged']:>4}/{row['n_frames']:<4} {env_short}")

    # --- Failure rate regimes ---
    print(f"\n--- By failure rate regime ---")
    df["failure_rate"] = df["n_failed"] / df["n_frames"]
    bins = [(0, 0.05, "low (0-5%)"), (0.05, 0.15, "moderate (5-15%)"),
            (0.15, 0.40, "high (15-40%)"), (0.40, 1.01, "extreme (40%+)")]
    for lo, hi, label in bins:
        sub = df[(df["failure_rate"] >= lo) & (df["failure_rate"] < hi)]
        print(f"\n  [{label}] — {len(sub)} runs")
        if len(sub) > 0:
            print_section(label, sub)

    print(f"\n{'='*72}\n")


def compare_sweeps(sweep_dirs):
    """Compare multiple sweeps side by side."""
    print(f"\n{'='*72}")
    print(f"SWEEP COMPARISON")
    print(f"{'='*72}")

    dfs = {}
    for d in sweep_dirs:
        csv_path = d / "sweep_summary.csv"
        if csv_path.exists():
            dfs[d.name] = pd.read_csv(csv_path)
            dfs[d.name]["failure_rate"] = dfs[d.name]["n_failed"] / dfs[d.name]["n_frames"]

    if not dfs:
        print("No sweep CSVs found.")
        return

    print(f"\n{'sweep':>55} {'runs':>5} {'impr':>5} {'worse':>5} {'Δ ATE':>8}")
    for name, df in sorted(dfs.items()):
        n = len(df)
        if "ate_delta_mean" in df.columns:
            imp = (df["ate_delta_mean"] < 0).sum()
            wor = (df["ate_delta_mean"] > 0).sum()
            delta = df["ate_delta_mean"].mean()
            print(f"  {name:>53} {n:>5} {imp:>5} {wor:>5} {delta:>+8.4f}")
        else:
            print(f"  {name:>53} {n:>5}     -     -        -")

    # Per-environment comparison
    print(f"\n--- Per environment ---")
    envs = set()
    for df in dfs.values():
        envs.update(df["env"].unique())
    for env in sorted(envs):
        print(f"\n  [{env}]")
        print(f"  {'sweep':>50} {'impr':>5} {'worse':>5} {'Δ ATE':>8}")
        for name, df in sorted(dfs.items()):
            sub = df[df["env"] == env]
            if len(sub) == 0:
                continue
            if "ate_delta_mean" in sub.columns:
                imp = (sub["ate_delta_mean"] < 0).sum()
                wor = (sub["ate_delta_mean"] > 0).sum()
                delta = sub["ate_delta_mean"].mean()
                print(f"  {name:>50} {imp:>5} {wor:>5} {delta:>+8.4f}")

    # By failure rate regime
    print(f"\n--- By failure rate regime ---")
    bins = [(0, 0.05, "low 0-5%"), (0.05, 0.15, "mod 5-15%"),
            (0.15, 0.40, "high 15-40%"), (0.40, 1.01, "extreme 40%+")]
    for lo, hi, label in bins:
        print(f"\n  [{label}]")
        print(f"  {'sweep':>50} {'runs':>5} {'impr':>5} {'Δ ATE':>8}")
        for name, df in sorted(dfs.items()):
            sub = df[(df["failure_rate"] >= lo) & (df["failure_rate"] < hi)]
            if len(sub) == 0:
                continue
            if "ate_delta_mean" in sub.columns:
                imp = (sub["ate_delta_mean"] < 0).sum()
                delta = sub["ate_delta_mean"].mean()
                print(f"  {name:>50} {len(sub):>5} {imp:>5} {delta:>+8.4f}")

    print(f"\n{'='*72}\n")


def main():
    parser = argparse.ArgumentParser(description="Analyze detector sweep results")
    parser.add_argument("--sweep_dir", type=str, default=None,
                        help="Specific sweep directory to analyze")
    parser.add_argument("--compare", action="store_true",
                        help="Compare all sweep directories found")
    args = parser.parse_args()

    analysis_dir = Path("analysis")

    if args.sweep_dir:
        analyze_sweep(Path(args.sweep_dir))
    elif args.compare:
        sweep_dirs = sorted(analysis_dir.glob("detector_sweep_*"))
        if sweep_dirs:
            compare_sweeps(sweep_dirs)
        else:
            print("No detector_sweep_* directories found in analysis/")
    else:
        # Analyze all sweeps individually, then compare
        sweep_dirs = sorted(analysis_dir.glob("detector_sweep_*"))
        for d in sweep_dirs:
            if (d / "sweep_summary.csv").exists():
                analyze_sweep(d)
        if len(sweep_dirs) > 1:
            compare_sweeps(sweep_dirs)


if __name__ == "__main__":
    main()
