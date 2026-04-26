#!/usr/bin/env python3
"""Cross-frontend sweep comparison.

Walks results/{seq_tag}/{frontend}/{corruption}/{param_subdir}/summary.json
for each frontend, builds a unified DataFrame, and produces:

  1. analysis/compare_{seq_tag}/data.csv    — long-format combined table
  2. analysis/compare_{seq_tag}/plots/      — overlay PNGs per metric
  3. analysis/compare_{seq_tag}/SUMMARY.md  — headline findings

Distinct from scripts/analyze_sweep.py (single-frontend deep dive).

Usage:
    # All available corruptions, both frontends, on Hospital Easy P000
    python scripts/compare_frontends.py --seq hospital_Easy_P000

    # Just blur:
    python scripts/compare_frontends.py --seq hospital_Easy_P000 --corruption gaussian_blur

    # On a different sequence:
    python scripts/compare_frontends.py --seq neighborhood_Easy_P000
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Reverse map of the short-name convention used by the pipeline
CORRUPTION_SHORT = {
    'gaussian_blur':  'blur',
    'gaussian_noise': 'noise',
    'shot_noise':     'shot',
    'brightness':     'bright',
    'contrast':       'ctr',
}


def parse_param_from_subdir(corruption, subdir):
    """results/.../gaussian_blur/blur2.5 -> 2.5"""
    short = CORRUPTION_SHORT.get(corruption, corruption)
    m = re.match(rf"^{re.escape(short)}([\d.]+)$", subdir)
    if m:
        return float(m.group(1))
    return None


def collect_runs(results_dir, seq_tag, frontends, corruptions):
    """Walk results/, return list of dicts (one per (frontend, corruption, param) point)."""
    rows = []
    seq_dir = Path(results_dir) / seq_tag
    if not seq_dir.exists():
        raise FileNotFoundError(f"No such sequence dir: {seq_dir}")

    for fe in frontends:
        fe_dir = seq_dir / fe
        if not fe_dir.exists():
            print(f"  [skip] {fe_dir} does not exist")
            continue

        # Clean baseline
        clean_summary = fe_dir / "clean" / "summary.json"
        if clean_summary.exists():
            with open(clean_summary) as f:
                s = json.load(f)
            rows.append(_flatten_summary(s, fe, "clean", 0.0))

        for c in corruptions:
            c_dir = fe_dir / c
            if not c_dir.exists():
                continue
            for sub in sorted(c_dir.iterdir()):
                if not sub.is_dir():
                    continue
                summary_path = sub / "summary.json"
                if not summary_path.exists():
                    continue
                param = parse_param_from_subdir(c, sub.name)
                if param is None:
                    print(f"  [warn] could not parse param from {sub.name}")
                    continue
                with open(summary_path) as f:
                    s = json.load(f)
                rows.append(_flatten_summary(s, fe, c, param))

    return rows


def _flatten_summary(s, frontend, corruption, param):
    """Pull headline scalars out of a nested summary.json into a flat dict."""
    pl = s.get('pipeline', {})
    ape = s.get('ape', {})
    rpe = s.get('rpe', {})
    rpe_ok = s.get('rpe_ok', {})
    entropy = s.get('match_entropy', {})
    pose_t = s.get('pose_temporal', {}) or {}
    lg = s.get('lightglue_aggregates', {}) or {}
    stop_hist = lg.get('stop_hist') or {}

    return {
        'frontend': frontend,
        'corruption': corruption,
        'param': param,
        'ok_frames': pl.get('ok_frames'),
        'failed_frames': pl.get('failed_frames'),
        'failure_rate': pl.get('failure_rate'),
        'avg_inliers': pl.get('avg_inliers'),
        'avg_inlier_ratio': pl.get('avg_inlier_ratio'),
        'kp_curr_mean': pl.get('kp_curr', {}).get('mean'),
        'ape_mean': ape.get('mean'),
        'ape_rmse': ape.get('rmse'),
        'rpe_mean': rpe.get('mean'),
        'rpe_ok_mean': rpe_ok.get('mean'),
        'rpe_ok_rmse': rpe_ok.get('rmse'),
        'entropy_mean': entropy.get('mean'),
        # Pose temporal consistency (frontend-agnostic; available on all runs
        # that have the new logging)
        'pose_R_angle_mean': pose_t.get('R_angle_mean_deg'),
        'pose_R_dev_mean':   pose_t.get('R_dev_mean_deg'),
        'pose_R_dev_p95':    pose_t.get('R_dev_p95_deg'),
        'pose_t_dev_mean':   pose_t.get('t_dev_mean_deg'),
        'pose_t_dev_p95':    pose_t.get('t_dev_p95_deg'),
        # LightGlue (SP only; None for SIFT)
        'lg_score_mean':    lg.get('score_mean_avg'),
        'lg_score_median':  lg.get('score_median_avg'),
        'lg_frac_matched':  lg.get('frac_matched0_avg'),
        'lg_match_mean':    lg.get('match0_mean_avg'),
        'lg_stop_mean':     lg.get('stop_mean'),
        'lg_prune_mean':    lg.get('prune0_mean_avg'),
        'lg_infer_ms':      lg.get('infer_ms_avg'),
        'lg_stop_at_9':     stop_hist.get('9', 0),  # extreme-effort frames
    }


# ---- Plotting ----

FRONTEND_STYLES = {
    'sift':       {'color': '#d35400', 'marker': 'o', 'label': 'SIFT'},
    'superpoint': {'color': '#2980b9', 'marker': 's', 'label': 'SP+LightGlue'},
}


def _plot_metric(df, corruption, ycol, ylabel, out_path,
                 title=None, ylog=False, both_frontends=True, vline_clean=True):
    """One panel: x=param, y=metric, lines per frontend."""
    sub = df[(df['corruption'] == corruption) | (df['corruption'] == 'clean')]
    if len(sub) == 0:
        return False

    fig, ax = plt.subplots(figsize=(6.5, 4.0))

    frontends = sub['frontend'].unique()
    plotted_anything = False

    for fe in frontends:
        if not both_frontends and fe == 'sift':
            continue
        feS = sub[sub['frontend'] == fe].copy()

        # Assemble (param, y) including the clean baseline at param=0
        clean_pt = feS[feS['corruption'] == 'clean']
        sweep_pts = feS[feS['corruption'] == corruption].sort_values('param')
        plot_df = pd.concat([clean_pt, sweep_pts])
        plot_df = plot_df.dropna(subset=[ycol])
        # A single point is not a curve — skip it instead of drawing a confusing dot
        if len(plot_df) < 2:
            continue

        style = FRONTEND_STYLES.get(fe, {'color': 'gray', 'marker': 'x', 'label': fe})
        ax.plot(plot_df['param'].values, plot_df[ycol].values,
                marker=style['marker'], color=style['color'],
                label=style['label'], linewidth=1.6, markersize=6)
        plotted_anything = True

    if not plotted_anything:
        plt.close(fig)
        return False

    if vline_clean:
        ax.axvline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
        ax.text(0.01, ax.get_ylim()[1], 'clean', rotation=90,
                va='top', ha='left', fontsize=8, color='gray')

    ax.set_xlabel(f"{corruption} parameter")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if ylog:
        ax.set_yscale('log')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def make_plots(df, out_dir, corruptions):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Headline metrics — both frontends.
    # Headline is the small set you'd want in a paper or methodology section.
    headline = [
        ('failure_rate',     'failure rate',                       False, True),
        ('ape_mean',         'ATE mean (m)',                       False, True),
        ('rpe_ok_mean',      'RPE-ok mean (m)',                    False, True),
        ('avg_inlier_ratio', 'avg inlier ratio (ok frames)',       False, True),
        ('entropy_mean',     'match spatial entropy (4x4)',        False, True),
        ('pose_R_dev_mean',  'rotation deviation from history (deg)', False, True),
        ('pose_t_dev_mean',  'translation direction deviation (deg)', False, True),
        ('avg_inliers',      'avg inliers per frame (ok)',         False, True),
        ('kp_curr_mean',     'mean keypoints per frame',           False, True),
    ]
    # SP-only signals — kept smaller; we drop redundant duplicates of mean/median/p25.
    lg_only = [
        ('lg_score_mean',     'LG mean match score',                       False),
        ('lg_frac_matched',   'LG fraction matched (matchability proxy)',  False),
        ('lg_match_mean',     'LG composite match0 mean',                  False),
        ('lg_stop_mean',      'LG mean stopping layer',                    False),
        ('lg_prune_mean',     'LG mean prune layer',                       False),
        ('lg_infer_ms',       'LG inference time (ms)',                    False),
    ]

    plotted = []
    for c in corruptions:
        for ycol, ylabel, ylog, both in headline:
            out = out_dir / f"{c}__{ycol}.png"
            ok = _plot_metric(df, c, ycol, ylabel, out,
                              title=f"{c} sweep — {ylabel}",
                              ylog=ylog, both_frontends=both)
            if ok:
                plotted.append(out)
        for ycol, ylabel, ylog in lg_only:
            out = out_dir / f"{c}__{ycol}.png"
            ok = _plot_metric(df, c, ycol, ylabel, out,
                              title=f"{c} sweep — {ylabel} (SP+LightGlue)",
                              ylog=ylog, both_frontends=False)
            if ok:
                plotted.append(out)
    return plotted


# ---- Markdown summary ----

def write_summary_md(df, out_path, seq_tag, corruptions):
    lines = []
    lines.append(f"# Cross-frontend sweep comparison — {seq_tag}\n")
    lines.append(f"Frontends: {sorted(df['frontend'].unique().tolist())}")
    lines.append(f"Corruptions: {corruptions}\n")

    # Clean baselines
    lines.append("## Clean baselines\n")
    clean = df[df['corruption'] == 'clean']
    if len(clean):
        cols = ['frontend', 'failure_rate', 'ape_mean', 'rpe_ok_mean',
                'avg_inliers', 'avg_inlier_ratio', 'entropy_mean',
                'pose_R_dev_mean', 'pose_t_dev_mean']
        present = [c for c in cols if c in clean.columns]
        lines.append(clean[present].to_markdown(index=False, floatfmt=".4f"))
        lines.append("")

    # Per-corruption headline tables
    for c in corruptions:
        sub = df[df['corruption'] == c].sort_values(['param', 'frontend'])
        if len(sub) == 0:
            continue
        lines.append(f"\n## {c}\n")
        cols = ['frontend', 'param', 'failure_rate', 'ape_mean',
                'rpe_ok_mean', 'avg_inlier_ratio', 'entropy_mean']
        present = [col for col in cols if col in sub.columns]
        lines.append(sub[present].to_markdown(index=False, floatfmt=".4f"))
        lines.append("")

        # Pose-temporal signals (frontend-agnostic, both rows present)
        if sub['pose_R_dev_mean'].notna().any():
            lines.append(f"\n### {c}: pose temporal consistency signals\n")
            cols = ['frontend', 'param', 'pose_R_angle_mean',
                    'pose_R_dev_mean', 'pose_R_dev_p95',
                    'pose_t_dev_mean', 'pose_t_dev_p95']
            present = [col for col in cols if col in sub.columns]
            lines.append(sub[present].to_markdown(index=False, floatfmt=".4f"))
            lines.append("")

        # LG signal table (SP only)
        sp = sub[sub['frontend'] == 'superpoint']
        if len(sp):
            lines.append(f"\n### {c}: LightGlue internal signals (SP only)\n")
            cols = ['param', 'lg_score_mean', 'lg_frac_matched',
                    'lg_match_mean', 'lg_stop_mean', 'lg_prune_mean',
                    'lg_stop_at_9']
            present = [col for col in cols if col in sp.columns]
            lines.append(sp[present].to_markdown(index=False, floatfmt=".4f"))
            lines.append("")

    # Quick automated observations
    lines.append("\n## Quick observations\n")
    obs = []
    for c in corruptions:
        sub_sift = df[(df['corruption'] == c) & (df['frontend'] == 'sift')].sort_values('param')
        sub_sp   = df[(df['corruption'] == c) & (df['frontend'] == 'superpoint')].sort_values('param')

        if len(sub_sift) >= 2:
            fr0 = sub_sift['failure_rate'].iloc[0]
            frN = sub_sift['failure_rate'].iloc[-1]
            obs.append(f"- **{c} / SIFT** failure rate: {fr0:.3f} -> {frN:.3f} "
                       f"across param {sub_sift['param'].iloc[0]:g}..{sub_sift['param'].iloc[-1]:g}")
        if len(sub_sp) >= 2:
            fr0 = sub_sp['failure_rate'].iloc[0]
            frN = sub_sp['failure_rate'].iloc[-1]
            obs.append(f"- **{c} / SP** failure rate: {fr0:.3f} -> {frN:.3f} "
                       f"across param {sub_sp['param'].iloc[0]:g}..{sub_sp['param'].iloc[-1]:g}")
        # Largest LG signal change
        if len(sub_sp) >= 2:
            for sig in ('lg_score_mean', 'lg_frac_matched', 'lg_stop_mean', 'lg_prune_mean'):
                if sig in sub_sp.columns and sub_sp[sig].notna().sum() >= 2:
                    s0 = sub_sp[sig].iloc[0]
                    sN = sub_sp[sig].iloc[-1]
                    delta = sN - s0
                    if abs(delta) > 0:
                        rel = (delta / s0 * 100) if s0 else float('inf')
                        obs.append(f"  - {sig}: {s0:.4f} -> {sN:.4f}  "
                                   f"({delta:+.4f}, {rel:+.1f}%)")

    if obs:
        lines.extend(obs)
    else:
        lines.append("(no observations generated)")

    out_path.write_text("\n".join(lines))


# ---- Main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="e.g. hospital_Easy_P000")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--analysis-dir", default="analysis")
    ap.add_argument("--frontends", nargs="+", default=["sift", "superpoint"])
    ap.add_argument("--corruption", nargs="+", default=None,
                    help="Filter to specific corruption types (default: all found)")
    args = ap.parse_args()

    # Auto-discover corruptions if not specified
    if args.corruption:
        corruptions = args.corruption
    else:
        seen = set()
        seq_dir = Path(args.results_dir) / args.seq
        for fe in args.frontends:
            fe_dir = seq_dir / fe
            if not fe_dir.exists():
                continue
            for c in fe_dir.iterdir():
                if c.is_dir() and c.name in CORRUPTION_SHORT:
                    seen.add(c.name)
        corruptions = sorted(seen)
        if not corruptions:
            print(f"ERROR: no corruption sweeps found under {seq_dir}/<frontend>/")
            return 1
        print(f"Auto-discovered corruptions: {corruptions}")

    print(f"Collecting runs for {args.seq}, frontends={args.frontends}")
    rows = collect_runs(args.results_dir, args.seq, args.frontends, corruptions)
    if not rows:
        print("ERROR: no runs found.")
        return 1

    df = pd.DataFrame(rows)
    print(f"Collected {len(df)} runs:")
    print(df.groupby(['frontend', 'corruption']).size().to_string())

    out_dir = Path(args.analysis_dir) / f"compare_{args.seq}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    csv_path = out_dir / "data.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    plotted = make_plots(df, plots_dir, corruptions)
    print(f"Wrote {len(plotted)} plots -> {plots_dir}/")

    md_path = out_dir / "SUMMARY.md"
    write_summary_md(df, md_path, args.seq, corruptions)
    print(f"Wrote {md_path}")

    print(f"\nDone. Open {md_path} first.")


if __name__ == "__main__":
    sys.exit(main() or 0)
