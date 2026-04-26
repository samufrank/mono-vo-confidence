#!/usr/bin/env python3
"""Cross-environment degradation comparison.

Reads per-sequence summary.json files across multiple sequences and overlays
degradation curves to show whether findings are environment-specific or
generalize. Each plot has one line per (sequence, frontend) pair.

The analysis question this answers:
  Does SP's robustness advantage hold across indoor (hospital), outdoor
  natural (japanesealley), and outdoor urban (neighborhood)?

Usage:
    # Default: all three environments at Easy P000/P001, both frontends
    python scripts/compare_environments.py

    # Specific subset:
    python scripts/compare_environments.py --seqs hospital_Easy_P000 neighborhood_Easy_P000

    # One frontend only:
    python scripts/compare_environments.py --frontends sift
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CORRUPTION_SHORT = {
    'gaussian_blur':  'blur',
    'gaussian_noise': 'noise',
    'shot_noise':     'shot',
    'brightness':     'bright',
    'contrast':       'ctr',
}

DEFAULT_SEQS = [
    'hospital_Easy_P000',
    'neighborhood_Easy_P000',
    'japanesealley_Easy_P001',
]

# Each (seq, frontend) gets a unique color and marker for at-a-glance distinction.
# Solid lines for SP, dashed for SIFT, color encodes environment.
SEQ_COLORS = {
    'hospital':       '#1f77b4',
    'neighborhood':   '#2ca02c',
    'japanesealley':  '#d62728',
}
FRONTEND_LINESTYLE = {
    'sift':       '--',
    'superpoint': '-',
}
FRONTEND_MARKER = {
    'sift':       'o',
    'superpoint': 's',
}


def parse_param_from_subdir(corruption, subdir):
    short = CORRUPTION_SHORT.get(corruption, corruption)
    m = re.match(rf"^{re.escape(short)}([\d.]+)$", subdir)
    if m:
        return float(m.group(1))
    return None


def env_from_seq_tag(seq_tag):
    """hospital_Easy_P000 -> hospital."""
    return seq_tag.split('_')[0]


def collect(results_dir, seqs, frontends, corruptions):
    rows = []
    for seq_tag in seqs:
        for fe in frontends:
            fe_dir = Path(results_dir) / seq_tag / fe
            if not fe_dir.exists():
                continue
            # Clean baseline
            clean_summary = fe_dir / "clean" / "summary.json"
            if clean_summary.exists():
                with open(clean_summary) as f:
                    s = json.load(f)
                rows.append(_flatten(s, seq_tag, fe, "clean", 0.0))
            for c in corruptions:
                c_dir = fe_dir / c
                if not c_dir.exists():
                    continue
                for sub in sorted(c_dir.iterdir()):
                    if not sub.is_dir():
                        continue
                    sp = sub / "summary.json"
                    if not sp.exists():
                        continue
                    param = parse_param_from_subdir(c, sub.name)
                    if param is None:
                        continue
                    with open(sp) as f:
                        s = json.load(f)
                    rows.append(_flatten(s, seq_tag, fe, c, param))
    return rows


def _flatten(s, seq_tag, frontend, corruption, param):
    pl = s.get('pipeline', {})
    ape = s.get('ape', {})
    rpe_ok = s.get('rpe_ok', {})
    entropy = s.get('match_entropy', {})
    pose_t = s.get('pose_temporal', {}) or {}
    lg = s.get('lightglue_aggregates', {}) or {}
    return {
        'seq_tag': seq_tag,
        'env': env_from_seq_tag(seq_tag),
        'frontend': frontend,
        'corruption': corruption,
        'param': param,
        'failure_rate': pl.get('failure_rate'),
        'ape_mean': ape.get('mean'),
        'rpe_ok_mean': rpe_ok.get('mean'),
        'avg_inlier_ratio': pl.get('avg_inlier_ratio'),
        'entropy_mean': entropy.get('mean'),
        'pose_R_dev_mean': pose_t.get('R_dev_mean_deg'),
        'pose_t_dev_mean': pose_t.get('t_dev_mean_deg'),
        'lg_score_mean': lg.get('score_mean_avg'),
        'lg_frac_matched': lg.get('frac_matched0_avg'),
        'lg_stop_mean': lg.get('stop_mean'),
    }


def _plot(df, corruption, ycol, ylabel, out_path, ylog=False):
    sub = df[(df['corruption'] == corruption) | (df['corruption'] == 'clean')].copy()
    if not len(sub):
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    plotted = False
    for (seq_tag, fe), grp in sub.groupby(['seq_tag', 'frontend']):
        clean_pt = grp[grp['corruption'] == 'clean']
        sweep_pts = grp[grp['corruption'] == corruption].sort_values('param')
        plot_df = pd.concat([clean_pt, sweep_pts]).dropna(subset=[ycol])
        if len(plot_df) < 2:
            continue
        env = env_from_seq_tag(seq_tag)
        ax.plot(plot_df['param'], plot_df[ycol],
                color=SEQ_COLORS.get(env, 'gray'),
                linestyle=FRONTEND_LINESTYLE.get(fe, ':'),
                marker=FRONTEND_MARKER.get(fe, 'x'),
                markersize=5, linewidth=1.4,
                label=f"{env} / {fe}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return False
    ax.axvline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.set_xlabel(f"{corruption} parameter")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{corruption} — {ylabel} across environments")
    if ylog:
        ax.set_yscale('log')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--analysis-dir", default="analysis")
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    ap.add_argument("--frontends", nargs="+", default=["sift", "superpoint"])
    ap.add_argument("--corruptions", nargs="+",
                    default=['gaussian_blur', 'gaussian_noise', 'brightness'])
    args = ap.parse_args()

    print(f"Sequences: {args.seqs}")
    print(f"Frontends: {args.frontends}")
    print(f"Corruptions: {args.corruptions}")

    rows = collect(args.results_dir, args.seqs, args.frontends, args.corruptions)
    if not rows:
        print("ERROR: no runs found.")
        return 1

    df = pd.DataFrame(rows)
    print(f"\nCollected {len(df)} runs:")
    print(df.groupby(['seq_tag', 'frontend', 'corruption']).size().to_string())

    out_dir = Path(args.analysis_dir) / "compare_environments"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    df.to_csv(out_dir / "data.csv", index=False)
    print(f"\nWrote {out_dir / 'data.csv'}")

    metrics = [
        ('failure_rate',     'failure rate',                       False),
        ('ape_mean',         'ATE mean (m)',                       False),
        ('rpe_ok_mean',      'RPE-ok mean (m)',                    False),
        ('avg_inlier_ratio', 'avg inlier ratio',                   False),
        ('entropy_mean',     'match spatial entropy (4x4)',        False),
        ('pose_R_dev_mean',  'rotation deviation (deg)',           False),
        ('pose_t_dev_mean',  'translation direction deviation (deg)', False),
    ]

    n_plotted = 0
    for c in args.corruptions:
        for ycol, ylabel, ylog in metrics:
            out = plots_dir / f"{c}__{ycol}.png"
            if _plot(df, c, ycol, ylabel, out, ylog=ylog):
                n_plotted += 1
    print(f"Wrote {n_plotted} plots to {plots_dir}/")

    # Summary table — clean baselines across environments
    md = ["# Cross-environment comparison\n",
          f"Sequences: {args.seqs}",
          f"Frontends: {args.frontends}",
          f"Corruptions: {args.corruptions}\n",
          "## Clean baselines\n"]
    clean = df[df['corruption'] == 'clean'].sort_values(['env', 'frontend'])
    if len(clean):
        cols = ['env', 'frontend', 'failure_rate', 'ape_mean', 'rpe_ok_mean',
                'avg_inlier_ratio', 'entropy_mean']
        present = [c for c in cols if c in clean.columns]
        md.append(clean[present].to_markdown(index=False, floatfmt=".4f"))
        md.append("")

    for c in args.corruptions:
        # Per-corruption table at the maximum severity (worst case)
        sub = df[df['corruption'] == c]
        if not len(sub):
            continue
        max_param = sub['param'].max()
        worst = sub[sub['param'] == max_param].sort_values(['env', 'frontend'])
        md.append(f"\n## {c} at param={max_param:g} (worst case)\n")
        cols = ['env', 'frontend', 'failure_rate', 'ape_mean', 'rpe_ok_mean',
                'avg_inlier_ratio', 'entropy_mean',
                'pose_R_dev_mean', 'pose_t_dev_mean']
        present = [col for col in cols if col in worst.columns]
        md.append(worst[present].to_markdown(index=False, floatfmt=".4f"))
        md.append("")

    md_path = out_dir / "SUMMARY.md"
    md_path.write_text("\n".join(md))
    print(f"Wrote {md_path}")
    print(f"\nDone. Open {md_path} first.")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
