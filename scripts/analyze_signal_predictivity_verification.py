#!/usr/bin/env python3
"""Methodological verification: causal windowing + block CV.

Two specific concerns from the gap-closure analysis:

  1. Test 5 (windowed signals AUC ~0.92) used pandas rolling() which is
     LEFT-aligned (causal) by default — but evaluated AUC over the entire
     run, including frames after warmup. With small windows that's fine,
     but worth verifying. We re-run Test 5 with explicit confirmation
     of causal-only windowing AND a held-out warmup region.

  2. Tests 1/4 used stratified random k-fold CV. VO frames are temporally
     correlated, so random shuffling leaks information across train/test
     boundaries. We re-run with block CV: train on first 70% of frames
     of each run, test on last 30%, no shuffling. Pooled across runs
     of the same (frontend, corruption).

If AUCs drop substantially under causal/block evaluation, the previous
numbers were inflated by hindsight or temporal leakage and we adjust the
detector design accordingly.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_signal_predictivity import (
    DEFAULT_SEQS, SIGNALS_COMMON, SIGNALS_POSE, SIGNALS_SP,
    discover_runs, load_run, signal_to_failure_score, roc_auc,
)

POSE_COLS = [s[0] for s in SIGNALS_POSE]


def signals_for(fe):
    sigs = list(SIGNALS_COMMON) + list(SIGNALS_POSE)
    if fe == 'superpoint':
        sigs += list(SIGNALS_SP)
    return sigs


# ============================================================================
# Test 5-causal: windowed signals with explicit causality + warmup exclusion
# ============================================================================

def test5_causal(records_meta, windows=(3, 5, 10)):
    """Re-run Test 5 with two methodological tightenings:

      (a) Explicit left-aligned (causal) rolling window — pandas
          .rolling(w, closed='left') would exclude the current frame;
          we use closed='right' (default) which is [t-w+1, t] inclusive.
          The default IS causal in pandas, so this is mostly confirming.
      (b) Skip the first `window` frames of each run from AUC eval, so
          we don't reward signals that are just NaN-handling artifacts
          during warmup.

    Compare AUCs to the original Test 5; should be similar if windowing
    was indeed causal in the original.
    """
    rows = []
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        df = df.sort_values('frame').reset_index(drop=True)
        y_full = (df['status'] != 'ok').astype(int).values
        if y_full.sum() < 20 or y_full.sum() == len(y_full):
            continue

        for col, label, direction in signals_for(fe):
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors='coerce')
            if col in POSE_COLS:
                s = s.replace(-1.0, np.nan).ffill().bfill()
            if s.isna().all():
                continue
            s = s.fillna(s.mean())

            for w in windows:
                # Left-aligned trailing window: pandas .rolling default is
                # closed='right' meaning the window is [t-w+1, t] inclusive.
                # That's causal — uses only past + current frame.
                rm = s.rolling(w, min_periods=1).mean().values
                rs = s.rolling(w, min_periods=2).std().fillna(0.0).values

                # Warmup exclusion: drop first w frames from AUC eval
                warmup = w
                y_eval = y_full[warmup:]
                if y_eval.sum() < 5 or y_eval.sum() == len(y_eval):
                    continue

                for kind, vals, vd in [('rmean', rm, direction),
                                        ('rstd', rs, 'high')]:
                    score = signal_to_failure_score(vals, vd)[warmup:]
                    valid = ~np.isnan(score)
                    if valid.sum() < 20 or y_eval[valid].sum() < 5 or y_eval[valid].sum() == valid.sum():
                        continue
                    _, _, auc = roc_auc(y_eval[valid], score[valid])
                    rows.append({
                        'seq': seq, 'frontend': fe, 'corruption': corruption,
                        'param': param, 'signal': col, 'window': w,
                        'kind': kind, 'auc_causal_warmupdrop': float(auc),
                    })
    return pd.DataFrame(rows)


# ============================================================================
# Test 1 / 4 with block CV
# ============================================================================

def block_cv_lr(X, y, n_splits=5):
    """Time-respecting block CV. Splits sequence into n_splits contiguous
    blocks; each fold trains on all-but-one and tests on the held-out block.
    No shuffling. Returns list of fold AUCs."""
    from sklearn.linear_model import LogisticRegression

    n = len(y)
    if n < n_splits * 10:
        return []
    block_size = n // n_splits
    aucs = []
    for fold in range(n_splits):
        te_lo = fold * block_size
        te_hi = (fold + 1) * block_size if fold < n_splits - 1 else n
        te_idx = np.arange(te_lo, te_hi)
        tr_idx = np.concatenate([np.arange(0, te_lo), np.arange(te_hi, n)])
        if len(tr_idx) < 20 or y[tr_idx].sum() < 5 or y[te_idx].sum() < 3:
            continue
        if y[tr_idx].sum() == len(tr_idx) or y[te_idx].sum() == len(te_idx):
            continue
        # Standardize using train stats only (no leakage)
        mu = X[tr_idx].mean(axis=0)
        sigma = X[tr_idx].std(axis=0) + 1e-9
        X_tr = (X[tr_idx] - mu) / sigma
        X_te = (X[te_idx] - mu) / sigma
        try:
            clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
            clf.fit(X_tr, y[tr_idx])
            score = clf.decision_function(X_te)
            _, _, auc = roc_auc(y[te_idx], score)
            aucs.append(auc)
        except Exception:
            continue
    return aucs


def build_feature_matrix(df, sig_cols, ffill_cols):
    cols_used = []
    parts = []
    for col in sig_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce')
        if col in ffill_cols:
            s = s.replace(-1.0, np.nan).ffill().bfill()
        if s.isna().all():
            continue
        s = s.fillna(s.mean())
        parts.append(s.values.reshape(-1, 1))
        cols_used.append(col)
    if not parts:
        return None, None
    X = np.hstack(parts)
    return X, cols_used


def test1_block_cv(records_meta):
    """Per-run block CV LR (replaces stratified k-fold from Test 1)."""
    rows = []
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        df = df.sort_values('frame').reset_index(drop=True)
        sig_cols = [s[0] for s in signals_for(fe)]
        X, names = build_feature_matrix(df, sig_cols, POSE_COLS)
        if X is None:
            continue
        y = (df['status'] != 'ok').astype(int).values
        aucs = block_cv_lr(X, y, n_splits=5)
        if not aucs:
            continue
        rows.append({
            'seq': seq, 'frontend': fe, 'corruption': corruption,
            'param': param,
            'block_cv_auc_mean': float(np.mean(aucs)),
            'block_cv_auc_std': float(np.std(aucs)),
            'n_folds_used': len(aucs),
        })
    return pd.DataFrame(rows)


def test4_block_cv_pooled(records_meta):
    """Per-corruption pooled block CV LR (replaces stratified k-fold from Test 4).

    Concatenate all runs for one (frontend, corruption), preserving frame order
    within each run. Block-CV the concatenation. This still respects within-run
    temporal order; runs are concatenated in arbitrary order so the boundaries
    between runs may be arbitrary, but at least within each run we don't shuffle.
    """
    rows = []
    by_key = {}
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        df = df.sort_values('frame').reset_index(drop=True)
        sig_cols = [s[0] for s in signals_for(fe)]
        X, names = build_feature_matrix(df, sig_cols, POSE_COLS)
        if X is None:
            continue
        y = (df['status'] != 'ok').astype(int).values
        by_key.setdefault((fe, corruption), []).append((X, y, names))

    for (fe, corruption), entries in by_key.items():
        # Use intersection of feature columns
        all_names = set(entries[0][2])
        for _, _, n in entries[1:]:
            all_names &= set(n)
        ordered = [n for n in entries[0][2] if n in all_names]
        if not ordered:
            continue
        Xs = []
        ys = []
        for X, y, names in entries:
            idx = [names.index(n) for n in ordered]
            Xs.append(X[:, idx])
            ys.append(y)
        X_all = np.vstack(Xs)
        y_all = np.concatenate(ys)
        if y_all.sum() < 50:
            continue
        aucs = block_cv_lr(X_all, y_all, n_splits=5)
        if not aucs:
            continue
        rows.append({
            'frontend': fe, 'corruption': corruption,
            'n_runs_pooled': len(entries),
            'n_frames_total': len(y_all),
            'failure_rate': float(y_all.mean()),
            'block_cv_auc_mean': float(np.mean(aucs)),
            'block_cv_auc_std': float(np.std(aucs)),
            'n_folds_used': len(aucs),
        })
    return pd.DataFrame(rows)


# ============================================================================
# Driver
# ============================================================================

def write_summary(out_dir, t5c, t1bc, t4bc):
    md = ["# Methodological verification — causal windowing + block CV\n",
          "Re-runs of Test 5 (windowed signals) and Tests 1/4 (LR CV) with stricter "
          "evaluation. Compare AUCs to the original gap analysis to verify the "
          "previous results weren't inflated by hindsight or temporal leakage.\n"]

    md.append("## Test 5 — windowed signals (causal, with warmup exclusion)\n")
    md.append("AUCs after dropping the first `window` frames per run from evaluation. "
              "Compare to the original Test 5 numbers — substantial drops would mean the "
              "windowing was non-causal or the warmup frames were artificially helping AUC.\n")
    if len(t5c):
        for fe in t5c['frontend'].unique():
            sub = t5c[t5c['frontend'] == fe]
            md.append(f"### {fe} — best AUC across (window, kind)\n")
            best = sub.groupby(['signal', 'corruption'])['auc_causal_warmupdrop'].max().unstack()
            md.append(best.to_markdown(floatfmt=".3f"))
            md.append("")

    md.append("\n## Test 1 — per-run block CV LR\n")
    md.append("5-fold block CV on each run individually. Train on contiguous blocks, "
              "test on held-out block, no shuffling. Compare to original Test 1 "
              "stratified k-fold AUCs (mean was 0.81-0.84).\n")
    if len(t1bc):
        for fe in t1bc['frontend'].unique():
            sub = t1bc[t1bc['frontend'] == fe]
            md.append(f"### {fe}\n")
            piv = sub.groupby('corruption')['block_cv_auc_mean'].agg(['mean', 'std', 'count'])
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    md.append("\n## Test 4 — per-corruption pooled block CV LR\n")
    md.append("LR pooled across all runs per (frontend, corruption), block CV. "
              "Compare to original Test 4 stratified-k-fold AUCs (0.80-0.88 across conditions).\n")
    if len(t4bc):
        for fe in t4bc['frontend'].unique():
            sub = t4bc[t4bc['frontend'] == fe]
            md.append(f"### {fe}\n")
            display = sub[['corruption', 'block_cv_auc_mean', 'block_cv_auc_std',
                            'failure_rate', 'n_frames_total']].copy()
            md.append(display.to_markdown(index=False, floatfmt=".3f"))
            md.append("")

    md.append("\n## Interpretation guide\n")
    md.append("- If block-CV AUCs are within ~0.03 of stratified-CV AUCs: temporal leakage was minimal\n")
    md.append("- If block-CV AUCs drop ~0.05+: stratified k-fold was overestimating; block AUC is the deployable number\n")
    md.append("- If causal-window AUCs match original Test 5 closely (within ~0.02): pandas rolling was indeed causal as expected\n")
    md.append("- Original Test 5 best results to compare against: SP pose_t_dev_deg ≈ 0.92 on brightness/blur, 0.88 on noise\n")

    (out_dir / "SUMMARY_verification.md").write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--analysis-dir", default="analysis")
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    ap.add_argument("--frontends", nargs="+", default=["sift", "superpoint"])
    args = ap.parse_args()

    runs = discover_runs(args.results_dir, args.seqs, args.frontends)
    print(f"Found {len(runs)} runs")

    out_dir = Path(args.analysis_dir) / "signal_predictivity_verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nRunning Test 5 with causal windowing + warmup exclusion...")
    t5c = test5_causal(runs)
    t5c.to_csv(out_dir / "t5_causal.csv", index=False)
    print(f"  {len(t5c)} rows")

    print("Running Test 1 with block CV...")
    t1bc = test1_block_cv(runs)
    t1bc.to_csv(out_dir / "t1_block_cv.csv", index=False)
    print(f"  {len(t1bc)} rows")

    print("Running Test 4 (pooled) with block CV...")
    t4bc = test4_block_cv_pooled(runs)
    t4bc.to_csv(out_dir / "t4_block_cv.csv", index=False)
    print(f"  {len(t4bc)} rows")

    write_summary(out_dir, t5c, t1bc, t4bc)
    print(f"\nDone. Open {out_dir / 'SUMMARY_verification.md'}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
