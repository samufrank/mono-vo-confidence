#!/usr/bin/env python3
"""
Batch analysis of a corruption sweep on a single sequence.

Reads all summary_*.json + metrics_*.csv files matching a sweep selector,
produces a CSV table of headline metrics, plots, and a markdown report.

Also computes per-frame GT translation magnitude for the sequence so that
failure clusters can be cross-referenced against intrinsic low-translation
segments — separating degradation-induced from motion-induced failures.

Usage:
    python scripts/analyze_sweep.py --corruption gaussian_blur \\
        --env hospital --difficulty Easy --seq P000

    # With explicit results dir and output dir:
    python scripts/analyze_sweep.py --corruption gaussian_blur \\
        --env hospital --difficulty Easy --seq P000 \\
        --results-dir results --analysis-dir analysis

Outputs (under analysis/{sweep_name}/):
    summary.csv         - one row per sweep point with all headline metrics
    failure_breakdown.csv - per-sweep-point status counts
    plots/              - PNG plots of all key metric vs. param curves
    report.md           - auto-generated markdown summary of findings
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


# Map of corruption short names (matches vo_pipeline.py CORRUPTION_SHORT)
CORRUPTION_SHORT = {
    'gaussian_blur':  'blur',
    'gaussian_noise': 'noise',
    'shot_noise':     'shot',
    'brightness':     'bright',
    'contrast':       'ctr',
}


def load_gt_translations(gt_tum_file):
    """Load GT trajectory from TUM file and return per-frame translation magnitude.

    Returns: list of floats, one per frame transition (n-1 entries for n frames).
    Index i is the translation magnitude from frame i to frame i+1.
    """
    poses = []  # list of (tx, ty, tz)
    with open(gt_tum_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            poses.append((float(parts[1]), float(parts[2]), float(parts[3])))
    deltas = []
    for i in range(1, len(poses)):
        dx = poses[i][0] - poses[i-1][0]
        dy = poses[i][1] - poses[i-1][1]
        dz = poses[i][2] - poses[i-1][2]
        deltas.append((dx*dx + dy*dy + dz*dz) ** 0.5)
    return deltas


def find_sweep_files(results_dir, env, difficulty, seq, corruption):
    """Find all summary JSONs matching this sweep selector.

    New layout:
        results/{seq_tag}/clean/summary.json          <- clean baseline
        results/{seq_tag}/{corruption}/blur2/summary.json  <- corruption runs

    Returns: list of (param_value, summary_path, metrics_path) tuples.
    """
    seq_tag = f"{env}_{difficulty}_{seq}"
    seq_dir = Path(results_dir) / seq_tag
    short = CORRUPTION_SHORT.get(corruption, corruption)

    if not seq_dir.exists():
        return []

    found = []

    # Clean baseline
    clean_summary = seq_dir / "clean" / "summary.json"
    clean_metrics = seq_dir / "clean" / "metrics.csv"
    if clean_summary.exists():
        found.append((0.0, clean_summary, clean_metrics))

    # Corruption runs: look in results/{seq_tag}/{corruption}/{short}{param}/summary.json
    corruption_dir = seq_dir / corruption
    if corruption_dir.exists():
        pattern = re.compile(rf"^{re.escape(short)}([0-9.]+)$")
        for subdir in corruption_dir.iterdir():
            if not subdir.is_dir():
                continue
            m = pattern.match(subdir.name)
            if m:
                param = float(m.group(1))
                summary_path = subdir / "summary.json"
                metrics_path = subdir / "metrics.csv"
                if summary_path.exists():
                    found.append((param, summary_path, metrics_path))

    return sorted(found)


def find_low_translation_regions(gt_deltas, threshold_frac=0.1, min_length=5):
    """Identify contiguous regions where GT translation is below `threshold_frac`
    of the median translation. These are the segments where holding pose is "free."

    Returns: list of (start_frame, end_frame) tuples.
    """
    if not gt_deltas:
        return []
    median = float(np.median(gt_deltas))
    threshold = median * threshold_frac
    regions = []
    in_region = False
    region_start = None
    for i, d in enumerate(gt_deltas):
        if d < threshold:
            if not in_region:
                in_region = True
                region_start = i + 1  # frame index (gt_deltas[i] is for transition i->i+1, count from 1)
        else:
            if in_region:
                if i - region_start + 1 >= min_length:
                    regions.append((region_start, i))
                in_region = False
    if in_region and len(gt_deltas) - region_start >= min_length:
        regions.append((region_start, len(gt_deltas)))
    return regions, median, threshold


def analyze_failure_split(metrics_rows, low_trans_regions):
    """Partition failures into 'inside low-translation regions' and 'outside'.

    Returns: dict with counts.
    """
    def in_low_trans(frame):
        for s, e in low_trans_regions:
            if s <= frame <= e:
                return True
        return False

    fail_inside = 0
    fail_outside = 0
    ok_inside = 0
    ok_outside = 0
    for r in metrics_rows:
        is_low = in_low_trans(int(r['frame']))
        is_ok = (r['status'] == 'ok')
        if is_low and is_ok: ok_inside += 1
        elif is_low and not is_ok: fail_inside += 1
        elif not is_low and is_ok: ok_outside += 1
        else: fail_outside += 1
    total_inside = ok_inside + fail_inside
    total_outside = ok_outside + fail_outside
    return {
        'fail_inside_low_trans': fail_inside,
        'fail_outside_low_trans': fail_outside,
        'ok_inside_low_trans': ok_inside,
        'ok_outside_low_trans': ok_outside,
        'fail_rate_inside': fail_inside / total_inside if total_inside else 0,
        'fail_rate_outside': fail_outside / total_outside if total_outside else 0,
    }


def load_metrics_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def make_plots(table, output_dir, sweep_name, low_trans_info=None):
    """Produce standard plots. Returns list of plot paths."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available, skipping plots")
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    params = [r['param'] for r in table]
    plots_to_make = [
        ('failure_rate', 'Failure rate', 'fraction', False),
        ('avg_inliers', 'Avg inliers (ok frames)', 'count', True),
        ('avg_inlier_ratio', 'Avg inlier ratio (ok frames)', 'fraction', False),
        ('kp_curr_mean', 'Mean keypoints per frame', 'count', True),
        ('ape_mean', 'APE mean', 'meters', False),
        ('ape_rmse', 'APE RMSE', 'meters', False),
        ('rpe_mean', 'RPE-1 mean (all frames)', 'meters', False),
        ('rpe_ok_mean', 'RPE-1 mean (ok frames only)', 'meters', False),
        ('rpe200_mean', 'RPE-200 mean (TartanAir convention)', 'meters', False),
    ]
    for key, label, units, log_y in plots_to_make:
        ys = [r.get(key) for r in table]
        # Filter Nones
        valid = [(p, y) for p, y in zip(params, ys) if y is not None]
        if not valid:
            continue
        xp, yp = zip(*valid)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(xp, yp, marker='o', linewidth=1.5)
        ax.set_xlabel(f'{sweep_name} parameter')
        ax.set_ylabel(f'{label} ({units})')
        ax.set_title(f'{label} vs {sweep_name}')
        if log_y:
            ax.set_yscale('log')
        ax.grid(alpha=0.3)
        out = output_dir / f"{key}_vs_param.png"
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        paths.append(out)

    # Special: split failure rate (inside vs outside low-translation regions)
    if any('fail_rate_inside' in r for r in table):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        in_vals = [r.get('fail_rate_inside') for r in table]
        out_vals = [r.get('fail_rate_outside') for r in table]
        ax.plot(params, in_vals, marker='o', label='Inside low-translation regions', linewidth=1.5)
        ax.plot(params, out_vals, marker='s', label='Outside low-translation regions', linewidth=1.5)
        ax.plot(params, [r['failure_rate'] for r in table], marker='x',
                label='Overall', linewidth=1.5, alpha=0.6, linestyle='--')
        ax.set_xlabel(f'{sweep_name} parameter')
        ax.set_ylabel('Failure rate')
        ax.set_title('Failure rate split: degradation- vs motion-induced')
        ax.legend()
        ax.grid(alpha=0.3)
        out = output_dir / "failure_rate_split.png"
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        paths.append(out)

    return paths


def write_report(table, low_trans_info, output_path, sweep_name, sequence_tag):
    """Write a markdown report summarizing the sweep."""
    lines = []
    lines.append(f"# Sweep analysis: {sweep_name} on {sequence_tag}")
    lines.append("")
    lines.append(f"Generated by `analyze_sweep.py`. {len(table)} sweep points analyzed.")
    lines.append("")

    # Headline numbers
    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| param | failure_rate | kp_curr mean | avg_inliers | inlier_ratio | APE mean | RPE-1 (ok only) | RPE-200 mean |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in table:
        ape = f"{r['ape_mean']:.3f}" if r.get('ape_mean') is not None else "—"
        rpe_ok = f"{r['rpe_ok_mean']:.4f}" if r.get('rpe_ok_mean') is not None else "—"
        rpe200 = f"{r['rpe200_mean']:.3f}" if r.get('rpe200_mean') is not None else "—"
        kp = f"{r['kp_curr_mean']:.0f}" if r.get('kp_curr_mean') is not None else "—"
        lines.append(f"| {r['param']:.3g} | {r['failure_rate']:.3f} | {kp} | {r['avg_inliers']:.1f} | "
                     f"{r['avg_inlier_ratio']:.3f} | {ape} | {rpe_ok} | {rpe200} |")
    lines.append("")

    # Failure split table
    if any('fail_rate_inside' in r for r in table):
        lines.append("## Failure split: motion-induced vs degradation-induced")
        lines.append("")
        regions, median_trans, threshold = low_trans_info
        lines.append(f"Low-translation region detection: GT translation < "
                     f"10% of median ({threshold:.4f}m vs median {median_trans:.4f}m), "
                     f"min length 5 frames.")
        lines.append("")
        lines.append(f"Identified {len(regions)} low-translation regions: " +
                     ", ".join(f"{s}-{e}" for s, e in regions))
        lines.append("")
        lines.append("| param | fail_rate (overall) | fail_rate (inside low-trans) | fail_rate (outside) | Δ |")
        lines.append("|---|---|---|---|---|")
        for r in table:
            inside = r.get('fail_rate_inside', 0)
            outside = r.get('fail_rate_outside', 0)
            delta = inside - outside
            lines.append(f"| {r['param']:.3g} | {r['failure_rate']:.3f} | "
                         f"{inside:.3f} | {outside:.3f} | {delta:+.3f} |")
        lines.append("")
        lines.append("**Interpretation**: if `Δ > 0`, failures concentrate in low-translation regions "
                     "(motion-amplified). If `Δ ≈ 0`, failures spread evenly (degradation-driven). "
                     "If `Δ < 0`, failures are *suppressed* in low-translation regions (unusual).")
        lines.append("")

    # Status breakdown
    lines.append("## Status breakdown by sweep point")
    lines.append("")
    lines.append("| param | ok | chirality_fail | insufficient_matches | E_failed |")
    lines.append("|---|---|---|---|---|")
    for r in table:
        sb = r.get('status_breakdown', {})
        lines.append(f"| {r['param']:.3g} | {sb.get('ok', 0)} | {sb.get('chirality_fail', 0)} | "
                     f"{sb.get('insufficient_matches', 0)} | {sb.get('E_failed', 0)} |")
    lines.append("")

    # Auto-flagged observations
    lines.append("## Auto-flagged observations")
    lines.append("")
    notes = []
    # Failure rate monotonicity
    fr = [r['failure_rate'] for r in table]
    if all(fr[i] <= fr[i+1] for i in range(len(fr)-1)):
        notes.append("Failure rate is monotonically non-decreasing in the sweep parameter — clean degradation curve.")
    else:
        non_mono = [(table[i]['param'], fr[i], table[i+1]['param'], fr[i+1])
                    for i in range(len(fr)-1) if fr[i] > fr[i+1]]
        notes.append(f"Failure rate is non-monotone in {len(non_mono)} step(s): " +
                     "; ".join(f"{a:.2g}->{c:.2g} ({b:.3f}->{d:.3f})" for a, b, c, d in non_mono))
    # Inlier ratio direction
    irs = [r['avg_inlier_ratio'] for r in table]
    if irs and irs[-1] > irs[0]:
        notes.append(f"Inlier *ratio* INCREASES under degradation ({irs[0]:.3f} -> {irs[-1]:.3f}). "
                     "Lowe ratio test filters to surviving strong matches; ratio is the wrong "
                     "signal for degradation detection — use inlier *count*.")
    # ATE non-monotonicity
    apes = [r.get('ape_mean') for r in table if r.get('ape_mean') is not None]
    if apes and len(apes) > 2:
        ape_min = min(apes)
        ape_clean = apes[0]
        if ape_min < 0.7 * ape_clean:
            notes.append(f"APE under degradation is sometimes BELOW clean baseline "
                         f"({ape_min:.3f} vs clean {ape_clean:.3f}). Likely Sim(3) alignment "
                         f"masking drift on heavily-failed trajectories. Treat ATE with caution; "
                         f"prefer failure rate + RPE on successful frames as headline metrics.")
    # RPE-ok monotonicity
    rpe_oks = [r.get('rpe_ok_mean') for r in table]
    rpe_oks_valid = [v for v in rpe_oks if v is not None]
    if len(rpe_oks_valid) >= 2:
        if all(rpe_oks_valid[i] <= rpe_oks_valid[i+1] for i in range(len(rpe_oks_valid)-1)):
            notes.append(f"RPE-1 (ok frames only) increases monotonically with degradation "
                         f"({rpe_oks_valid[0]:.4f} -> {rpe_oks_valid[-1]:.4f}). "
                         "Successful-frame estimation quality degrades consistently.")
        else:
            notes.append(f"RPE-1 (ok frames only) ranges from {min(rpe_oks_valid):.4f} to "
                         f"{max(rpe_oks_valid):.4f}. Non-monotone behavior may reflect "
                         "RANSAC consensus tightening with fewer matches.")
    # RPE all-frames vs ok-only comparison
    rpe_all = [r.get('rpe_mean') for r in table if r.get('rpe_mean') is not None]
    if rpe_all and rpe_oks_valid and len(rpe_all) >= 3:
        if rpe_all[-1] < rpe_all[0] and rpe_oks_valid[-1] > rpe_oks_valid[0]:
            notes.append("RPE-1 (all frames) DECREASES while RPE-1 (ok only) INCREASES. "
                         "Held-pose frames produce RPE≈0, contaminating the all-frames average. "
                         "Use RPE-ok-only for honest estimation-quality assessment.")
    # Keypoint collapse
    kps = [r.get('kp_curr_mean') for r in table if r.get('kp_curr_mean') is not None]
    if kps and len(kps) >= 2 and kps[0] > 0:
        collapse_ratio = kps[-1] / kps[0]
        notes.append(f"Keypoint count: {kps[0]:.0f} (clean) -> {kps[-1]:.0f} "
                     f"(max degradation) = {collapse_ratio:.1%} survival. "
                     f"Min kp at max degradation: {table[-1].get('kp_curr_min', '?')}.")
    for n in notes:
        lines.append(f"- {n}")
    lines.append("")

    output_path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--analysis-dir", default="analysis")
    parser.add_argument("--env", required=True)
    parser.add_argument("--difficulty", required=True, choices=["Easy", "Hard"])
    parser.add_argument("--seq", required=True)
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--low-trans-threshold", type=float, default=0.1,
                        help="Low-translation threshold as fraction of median GT translation")
    parser.add_argument("--low-trans-min-length", type=int, default=5)
    args = parser.parse_args()

    sequence_tag = f"{args.env}_{args.difficulty}_{args.seq}"
    sweep_name = f"{args.corruption}_{sequence_tag}"
    out_dir = Path(args.analysis_dir) / sweep_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find all summaries for this sweep
    found = find_sweep_files(args.results_dir, args.env, args.difficulty, args.seq, args.corruption)
    if not found:
        print(f"No sweep files found matching {sweep_name}")
        return 1
    print(f"Found {len(found)} sweep points")

    # Load GT translations (shared per sequence at seq_dir/gt.tum)
    gt_tum = Path(args.results_dir) / sequence_tag / "gt.tum"
    low_trans_info = None
    if gt_tum.exists():
        gt_deltas = load_gt_translations(gt_tum)
        regions, median_trans, threshold = find_low_translation_regions(
            gt_deltas, args.low_trans_threshold, args.low_trans_min_length)
        low_trans_info = (regions, median_trans, threshold)
        print(f"GT median translation: {median_trans:.4f}m, threshold: {threshold:.4f}m")
        print(f"Identified {len(regions)} low-translation regions: " +
              ", ".join(f"{s}-{e}" for s, e in regions))
    else:
        print(f"WARNING: no GT file at {gt_tum}; failure-split analysis skipped")
        regions = []

    # Build the table
    table = []
    for param, summary_path, metrics_path in found:
        with open(summary_path) as f:
            d = json.load(f)
        ape = d.get('ape', {}) or {}
        rpe = d.get('rpe', {}) or {}
        rpe200 = d.get('rpe200', {}) or {}
        p = d.get('pipeline', {}) or {}

        # Status breakdown and extra stats from per-frame CSV
        status_counts = {}
        failure_split = {}
        median_inliers = None
        if metrics_path.exists():
            metrics_rows = load_metrics_csv(metrics_path)
            status_counts = dict(Counter(r['status'] for r in metrics_rows))
            if regions:
                failure_split = analyze_failure_split(metrics_rows, regions)
            # Median inliers on ok frames
            ok_inliers = [int(r['inliers']) for r in metrics_rows if r['status'] == 'ok']
            if ok_inliers:
                median_inliers = float(np.median(ok_inliers))

        # New fields from updated pipeline
        rpe_ok = d.get('rpe_ok', {}) or {}
        kp_curr_stats = p.get('kp_curr', {}) or {}

        row = {
            'param': param,
            'ok_frames': p.get('ok_frames'),
            'failed_frames': p.get('failed_frames'),
            'failure_rate': p.get('failure_rate'),
            'avg_inliers': p.get('avg_inliers'),
            'median_inliers': median_inliers,
            'avg_inlier_ratio': p.get('avg_inlier_ratio'),
            'kp_curr_mean': kp_curr_stats.get('mean'),
            'kp_curr_min': kp_curr_stats.get('min'),
            'ape_mean': ape.get('mean'),
            'ape_median': ape.get('median'),
            'ape_rmse': ape.get('rmse'),
            'ape_max': ape.get('max'),
            'rpe_mean': rpe.get('mean'),
            'rpe_ok_mean': rpe_ok.get('mean'),
            'rpe200_mean': rpe200.get('mean') if rpe200 else None,
            'status_breakdown': status_counts,
        }
        row.update(failure_split)
        table.append(row)

    # Write summary CSV
    summary_csv = out_dir / "summary.csv"
    fields = ['param', 'ok_frames', 'failed_frames', 'failure_rate',
              'avg_inliers', 'median_inliers', 'avg_inlier_ratio',
              'kp_curr_mean', 'kp_curr_min',
              'ape_mean', 'ape_median', 'ape_rmse', 'ape_max',
              'rpe_mean', 'rpe_ok_mean', 'rpe200_mean',
              'fail_rate_inside', 'fail_rate_outside']
    with open(summary_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in table:
            w.writerow(r)
    print(f"Summary CSV -> {summary_csv}")

    # Write status breakdown CSV
    breakdown_csv = out_dir / "failure_breakdown.csv"
    all_statuses = set()
    for r in table:
        all_statuses.update(r.get('status_breakdown', {}).keys())
    bd_fields = ['param'] + sorted(all_statuses)
    with open(breakdown_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=bd_fields)
        w.writeheader()
        for r in table:
            row = {'param': r['param']}
            row.update(r.get('status_breakdown', {}))
            w.writerow(row)
    print(f"Status breakdown -> {breakdown_csv}")

    # Plots
    plots = make_plots(table, out_dir / "plots", args.corruption, low_trans_info)
    print(f"Generated {len(plots)} plots in {out_dir}/plots/")

    # Report
    report_path = out_dir / "report.md"
    write_report(table, low_trans_info, report_path, args.corruption, sequence_tag)
    print(f"Report -> {report_path}")

    return 0


if __name__ == "__main__":
    exit(main())
