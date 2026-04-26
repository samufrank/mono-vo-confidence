#!/usr/bin/env python3
"""Compare two frontends on the ok-frame intersection.

Addresses the bias in cross-frontend RPE-ok comparison: if frontend A fails
on hard frames and frontend B attempts them, B's RPE-ok is inflated by
intrinsically-hard geometry and A's is deflated by selection. The honest
comparison is on frames both frontends successfully processed.

Usage:
    # Compare the clean runs (default):
    python scripts/compare_ok_intersection.py --seq hospital_Easy_P000

    # Compare the same corruption point:
    python scripts/compare_ok_intersection.py --seq hospital_Easy_P000 \
        --run gaussian_blur/blur2

    # Specify alternate frontends:
    python scripts/compare_ok_intersection.py --seq hospital_Easy_P000 \
        --a sift --b superpoint --run clean

Outputs:
    stdout table with both-ok, A-only, B-only, neither counts and RPE stats.
    If a --out path is given, writes a small JSON summary too.
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


def load_metrics(results_dir, seq, frontend, run):
    path = Path(results_dir) / seq / frontend / run / "metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path)
    df['frontend'] = frontend
    return df, path


def rpe_stats(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    if len(s) == 0:
        return {'n': 0, 'mean': None, 'median': None, 'rmse': None}
    return {
        'n': int(len(s)),
        'mean': float(s.mean()),
        'median': float(s.median()),
        'rmse': float(np.sqrt((s ** 2).mean())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seq", required=True, help="e.g. hospital_Easy_P000")
    ap.add_argument("--a", default="sift")
    ap.add_argument("--b", default="superpoint")
    ap.add_argument("--run", default="clean",
                    help="e.g. clean, gaussian_blur/blur2")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    df_a, path_a = load_metrics(args.results_dir, args.seq, args.a, args.run)
    df_b, path_b = load_metrics(args.results_dir, args.seq, args.b, args.run)

    print(f"A: {args.a}  {path_a}")
    print(f"B: {args.b}  {path_b}")

    # Join on frame
    merged = df_a.merge(df_b, on='frame', how='outer', suffixes=('_a', '_b'))
    total = len(merged)

    both_ok = merged[(merged['status_a'] == 'ok') & (merged['status_b'] == 'ok')]
    a_only = merged[(merged['status_a'] == 'ok') & (merged['status_b'] != 'ok')]
    b_only = merged[(merged['status_a'] != 'ok') & (merged['status_b'] == 'ok')]
    neither = merged[(merged['status_a'] != 'ok') & (merged['status_b'] != 'ok')]

    print(f"\nFrame partition (n={total}):")
    print(f"  both ok:       {len(both_ok):>4d}  ({len(both_ok)/total*100:5.1f}%)")
    print(f"  only {args.a:<10} {len(a_only):>4d}  ({len(a_only)/total*100:5.1f}%)")
    print(f"  only {args.b:<10} {len(b_only):>4d}  ({len(b_only)/total*100:5.1f}%)")
    print(f"  neither ok:    {len(neither):>4d}  ({len(neither)/total*100:5.1f}%)")

    # Fair comparison: both-ok RPE
    rpe_a_both = rpe_stats(both_ok['rpe_a'])
    rpe_b_both = rpe_stats(both_ok['rpe_b'])

    print(f"\nRPE-1 on both-ok intersection (n={rpe_a_both['n']}):")
    print(f"  {args.a:<12} mean={rpe_a_both['mean']:.4f}  "
          f"median={rpe_a_both['median']:.4f}  rmse={rpe_a_both['rmse']:.4f}")
    print(f"  {args.b:<12} mean={rpe_b_both['mean']:.4f}  "
          f"median={rpe_b_both['median']:.4f}  rmse={rpe_b_both['rmse']:.4f}")
    if rpe_a_both['mean'] is not None and rpe_b_both['mean'] is not None:
        ratio = rpe_b_both['mean'] / rpe_a_both['mean']
        print(f"  ratio {args.b}/{args.a}: {ratio:.3f}  "
              f"({'B better' if ratio < 1 else 'A better'} on shared frames)")

    # B-only frames: are these the hard frames A punted on?
    if len(b_only):
        print(f"\nFrames where only {args.b} succeeded (n={len(b_only)}):")
        rpe_b_only = rpe_stats(b_only['rpe_b'])
        print(f"  {args.b} RPE-1: mean={rpe_b_only['mean']:.4f}  "
              f"median={rpe_b_only['median']:.4f}  rmse={rpe_b_only['rmse']:.4f}")

        # gt_translation distribution on these frames: should be low if these
        # are intrinsically hard (chirality-prone) frames A's pipeline skipped
        if 'gt_translation_b' in b_only.columns:
            gt = pd.to_numeric(b_only['gt_translation_b'], errors='coerce').dropna()
            if len(gt):
                print(f"  gt_translation on these frames: "
                      f"median={gt.median():.4f}m  mean={gt.mean():.4f}m  "
                      f"p10={gt.quantile(0.1):.4f}m  p90={gt.quantile(0.9):.4f}m")
                # Reference: low-translation threshold used in session 2 was 0.05m
                lo = (gt < 0.05).sum()
                print(f"  frames with gt_translation<0.05m: {lo}/{len(gt)} "
                      f"({lo/len(gt)*100:.0f}%)")

        # Show status breakdown of A on these frames: what failure mode?
        if 'status_a' in b_only.columns:
            status_counts = b_only['status_a'].value_counts()
            print(f"  {args.a} status on these frames: "
                  f"{dict(status_counts)}")

    if len(a_only):
        print(f"\nFrames where only {args.a} succeeded (n={len(a_only)}):")
        rpe_a_only = rpe_stats(a_only['rpe_a'])
        print(f"  {args.a} RPE-1: mean={rpe_a_only['mean']:.4f}  "
              f"median={rpe_a_only['median']:.4f}  rmse={rpe_a_only['rmse']:.4f}")
        if 'status_b' in a_only.columns:
            status_counts = a_only['status_b'].value_counts()
            print(f"  {args.b} status on these frames: "
                  f"{dict(status_counts)}")

    # Full-sequence numbers for reference (biased but widely reported)
    rpe_a_full = rpe_stats(df_a[df_a['status'] == 'ok']['rpe'])
    rpe_b_full = rpe_stats(df_b[df_b['status'] == 'ok']['rpe'])
    print(f"\nFull-sequence RPE-ok (biased by failure-set asymmetry):")
    print(f"  {args.a:<12} n={rpe_a_full['n']:>4d}  mean={rpe_a_full['mean']:.4f}")
    print(f"  {args.b:<12} n={rpe_b_full['n']:>4d}  mean={rpe_b_full['mean']:.4f}")

    # Entropy comparison on both-ok (if available on both sides)
    if 'match_entropy_4x4_a' in both_ok.columns and 'match_entropy_4x4_b' in both_ok.columns:
        ea = pd.to_numeric(both_ok['match_entropy_4x4_a'], errors='coerce').dropna()
        eb = pd.to_numeric(both_ok['match_entropy_4x4_b'], errors='coerce').dropna()
        if len(ea) and len(eb):
            print(f"\nMatch entropy (4x4) on both-ok:")
            print(f"  {args.a:<12} mean={ea.mean():.4f}  median={ea.median():.4f}")
            print(f"  {args.b:<12} mean={eb.mean():.4f}  median={eb.median():.4f}")

    if args.out:
        out = {
            'seq': args.seq, 'run': args.run, 'a': args.a, 'b': args.b,
            'partition': {
                'both_ok': len(both_ok), 'a_only': len(a_only),
                'b_only': len(b_only), 'neither': len(neither),
                'total': total,
            },
            'rpe_both_ok': {args.a: rpe_a_both, args.b: rpe_b_both},
            'rpe_full': {args.a: rpe_a_full, args.b: rpe_b_full},
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    exit(main() or 0)
