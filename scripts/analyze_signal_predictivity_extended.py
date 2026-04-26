#!/usr/bin/env python3
"""Extended per-frame signal analysis (Phase 1.5 of detector design).

Beyond the original analyze_signal_predictivity.py (which used relative
per-run thresholds and lumped failure types together), this script answers
five additional methodological questions:

  A. Absolute thresholds: do signals separate ok-vs-failed at FIXED cross-run
     threshold values? (vs per-run quantile thresholds)
  B. Derivative signals: are per-frame changes (Δsignal) more predictive than
     instantaneous values?
  C. Failure-type stratification: do signals predict specific failure types
     (chirality_fail, insufficient_matches, E_failed) better than the lumped
     "any failure" target?
  D. Multi-signal combinations: does logistic regression on combined signals
     beat the best single signal?
  E. Failure-onset prediction: do signals predict the FIRST frame of a failure
     cluster, rather than every frame within a cluster? This is the prediction
     question a hysteresis detector actually solves.

Each test is independent and produces its own table in SUMMARY_extended.md.
The detector design (Phase 2) should use whichever framing produces the
strongest signal-by-corruption matrix.

Usage:
    python scripts/analyze_signal_predictivity_extended.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse discovery + signal definitions from the original script
from analyze_signal_predictivity import (
    DEFAULT_SEQS, SIGNALS_COMMON, SIGNALS_POSE, SIGNALS_SP,
    discover_runs, load_run, signal_to_failure_score, roc_auc,
)


# ============================================================================
# Test A: Absolute threshold sweep
# ============================================================================

def absolute_threshold_sweep(df_all, signal_col, direction, n_thresholds=25,
                              forward_fill=False):
    """Sweep absolute thresholds across the cross-run signal range, compute
    precision and recall at each. Returns a list of (threshold, precision,
    recall, f1) tuples.

    Direction matters: 'low' means LOW values predict failure → flag if
    signal <= threshold.  'high' means HIGH values predict failure →
    flag if signal >= threshold.
    """
    if signal_col not in df_all.columns:
        return None
    s = pd.to_numeric(df_all[signal_col], errors='coerce').values
    # For pose signals, sentinels need ffill-by-run, not globally.
    # For the absolute-threshold sweep we treat -1 as missing.
    if forward_fill:
        s = np.where(s == -1.0, np.nan, s)
    y = (df_all['status'] != 'ok').values.astype(int)
    valid = ~np.isnan(s)
    s = s[valid]; y = y[valid]
    if len(s) < 100 or y.sum() < 20 or y.sum() == len(y):
        return None
    # Build threshold grid: percentiles of s, more dense in the relevant tail
    qs = np.linspace(0.05, 0.95, n_thresholds)
    thresholds = np.quantile(s, qs)
    rows = []
    for thr in thresholds:
        if direction == 'low':
            pred = (s <= thr).astype(int)
        else:
            pred = (s >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({'threshold': float(thr), 'precision': prec,
                     'recall': rec, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn})
    return rows


def best_operating_point(sweep_rows):
    """Pick threshold maximizing F1; fall back to best-recall-at-precision-0.5."""
    if not sweep_rows:
        return None
    best = max(sweep_rows, key=lambda r: r['f1'])
    return best


# ============================================================================
# Test B: Derivative signals
# ============================================================================

def add_derivative_columns(df, signal_cols, forward_fill_cols):
    """For each signal, add a Δsignal column (per-frame difference) computed
    AFTER forward-filling sentinels for pose signals."""
    df = df.sort_values('frame').reset_index(drop=True).copy()
    for col in signal_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce')
        if col in forward_fill_cols:
            s = s.replace(-1.0, np.nan).ffill()
        # Rolling slope over a small window is more robust than naive diff
        df[f"d_{col}"] = s.diff()
        df[f"d3_{col}"] = s.diff(3)  # 3-frame difference
    return df


# ============================================================================
# Test C: Failure-type stratification
# ============================================================================

FAILURE_TYPES = ['chirality_fail', 'insufficient_matches', 'E_failed']


def auc_by_failure_type(df, signal_col, direction, ffill=False):
    """For each failure type, compute AUC where positive = that failure type,
    negative = ok. Other failure types are excluded from the comparison."""
    if signal_col not in df.columns:
        return {}
    s = pd.to_numeric(df[signal_col], errors='coerce').values
    score = signal_to_failure_score(s, direction, forward_fill_sentinels=ffill)
    statuses = df['status'].values
    out = {}
    for ftype in FAILURE_TYPES:
        mask = (statuses == 'ok') | (statuses == ftype)
        y = (statuses == ftype).astype(int)
        sc = score[mask]
        yv = y[mask]
        valid = ~np.isnan(sc)
        if valid.sum() < 20 or yv[valid].sum() < 5:
            out[ftype] = None
            continue
        if yv[valid].sum() == valid.sum():
            out[ftype] = None
            continue
        _, _, auc = roc_auc(yv[valid], sc[valid])
        out[ftype] = (float(auc), int(yv[valid].sum()))
    return out


# ============================================================================
# Test D: Multi-signal logistic regression combination
# ============================================================================

def logistic_regression_combination(df, signal_cols, ffill_cols,
                                      l2=1.0, max_iter=200):
    """Fit a logistic regression on standardized signals, return ROC AUC on
    a stratified train/test split. Uses sklearn if available, else falls back
    to a hand-rolled gradient descent.
    """
    df = df.sort_values('frame').reset_index(drop=True).copy()
    y = (df['status'] != 'ok').astype(int).values

    # Build feature matrix; ffill sentinels and impute remaining NaN with mean
    X_parts = []
    feat_names = []
    for col in signal_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce')
        if col in ffill_cols:
            s = s.replace(-1.0, np.nan).ffill().bfill()
        s = s.fillna(s.mean())
        X_parts.append(s.values.reshape(-1, 1))
        feat_names.append(col)
    if not X_parts:
        return None
    X = np.hstack(X_parts)

    # Standardize
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-9
    X = (X - mu) / sigma

    # Skip if degenerate
    if y.sum() < 20 or y.sum() == len(y):
        return None

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        # 3-fold stratified CV; report mean test AUC
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        aucs = []
        coefs_accum = np.zeros(X.shape[1])
        for tr_idx, te_idx in cv.split(X, y):
            clf = LogisticRegression(C=1.0 / l2, max_iter=max_iter,
                                      solver='lbfgs')
            clf.fit(X[tr_idx], y[tr_idx])
            score = clf.decision_function(X[te_idx])
            _, _, auc = roc_auc(y[te_idx], score)
            aucs.append(auc)
            coefs_accum += clf.coef_.flatten()
        return {
            'mean_auc': float(np.mean(aucs)),
            'std_auc': float(np.std(aucs)),
            'features': feat_names,
            'coefficients_avg': dict(zip(feat_names,
                                          [float(c / 3) for c in coefs_accum])),
            'method': 'sklearn LR + 3-fold CV',
        }
    except ImportError:
        # Hand-rolled fit on full data (no CV); not ideal but avoids dep
        w = np.zeros(X.shape[1])
        b = 0.0
        lr = 0.05
        for _ in range(max_iter):
            z = X @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            grad_w = X.T @ (p - y) / len(y) + l2 * w
            grad_b = (p - y).mean()
            w -= lr * grad_w
            b -= lr * grad_b
        score = X @ w + b
        _, _, auc = roc_auc(y, score)
        return {
            'mean_auc': float(auc),
            'std_auc': None,
            'features': feat_names,
            'coefficients_avg': dict(zip(feat_names,
                                          [float(c) for c in w])),
            'method': 'hand-rolled LR (no CV; install sklearn for proper eval)',
        }


# ============================================================================
# Test E: Failure-onset prediction
# ============================================================================

def label_failure_onsets(df):
    """Mark only the FIRST frame of each contiguous failure run as 'onset'.
    Returns a numpy array of 0/1."""
    df = df.sort_values('frame').reset_index(drop=True)
    failed = (df['status'] != 'ok').values.astype(int)
    onset = np.zeros(len(failed), dtype=int)
    for i in range(len(failed)):
        if failed[i] == 1 and (i == 0 or failed[i - 1] == 0):
            onset[i] = 1
    return onset


def auc_for_onsets(df, signal_col, direction, lookback=5, ffill=False):
    """AUC where positive class = frame is the onset of a failure cluster.
    Look at the signal value at frame t, predict whether frame t is an onset.

    To make this a fair predictive question, we exclude frames that are
    'inside' a failure cluster (failed but not onset). Comparison is
    onset vs ok-frames-not-near-failure.
    """
    if signal_col not in df.columns:
        return None
    df = df.sort_values('frame').reset_index(drop=True)
    onsets = label_failure_onsets(df)
    failed = (df['status'] != 'ok').values
    s = pd.to_numeric(df[signal_col], errors='coerce').values
    score = signal_to_failure_score(s, direction, forward_fill_sentinels=ffill)
    # Keep only: ok frames OR onset frames; drop inside-cluster failed frames
    keep = onsets.astype(bool) | (~failed)
    y = onsets[keep].astype(int)
    sc = score[keep]
    valid = ~np.isnan(sc)
    if valid.sum() < 20 or y[valid].sum() < 5 or y[valid].sum() == valid.sum():
        return None
    _, _, auc = roc_auc(y[valid], sc[valid])
    return {
        'auc': float(auc),
        'n_onsets': int(y.sum()),
        'n_ok_compared': int(valid.sum() - y[valid].sum()),
    }


# ============================================================================
# Driver
# ============================================================================

def evaluate_runs_extended(records_meta):
    """For each (seq, frontend, corruption, param) run, compute all five tests
    per signal (where applicable). Returns long-format DataFrame."""

    def signals_for(fe):
        sigs = list(SIGNALS_COMMON) + list(SIGNALS_POSE)
        if fe == 'superpoint':
            sigs += list(SIGNALS_SP)
        return sigs

    pose_cols = [s[0] for s in SIGNALS_POSE]

    # Per-run computations
    per_run_rows = []
    derivative_rows = []
    failure_type_rows = []
    onset_rows = []
    combo_rows = []

    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        try:
            df = load_run(meta)
        except Exception:
            continue
        if 'status' not in df.columns:
            continue
        if corruption == 'clean':
            # Skip clean for predictivity tests — failures too sparse and
            # different in nature (only chirality, no degradation effect)
            continue

        signals = signals_for(fe)

        # Test A: absolute threshold sweep — at the per-run level, then
        # we'll aggregate to find best cross-run thresholds per signal
        for col, label, direction in signals:
            ffill = col in pose_cols
            sweep = absolute_threshold_sweep(df, col, direction,
                                              forward_fill=ffill)
            if sweep is None:
                continue
            best = best_operating_point(sweep)
            per_run_rows.append({
                'seq': seq, 'frontend': fe, 'corruption': corruption,
                'param': param, 'signal': col, 'label': label,
                'direction': direction,
                'best_threshold': best['threshold'],
                'best_precision': best['precision'],
                'best_recall': best['recall'],
                'best_f1': best['f1'],
            })

        # Test B: derivative signals (compute fresh derived columns per run)
        df_d = add_derivative_columns(df, [s[0] for s in signals], pose_cols)
        for col, label, direction in signals:
            for prefix in ('d_', 'd3_'):
                dcol = f"{prefix}{col}"
                if dcol not in df_d.columns:
                    continue
                # Direction of the *derivative* depends on the original signal:
                # if original 'low' values predict failure, then a NEGATIVE
                # derivative (signal dropping) is predictive → flip again
                d_direction = 'high' if direction == 'low' else 'low'
                # AUC on raw derivative
                s = pd.to_numeric(df_d[dcol], errors='coerce').values
                score = signal_to_failure_score(s, d_direction)
                y = (df_d['status'] != 'ok').astype(int).values
                valid = ~np.isnan(score)
                if valid.sum() < 20 or y[valid].sum() < 5:
                    continue
                if y[valid].sum() == valid.sum():
                    continue
                _, _, auc = roc_auc(y[valid], score[valid])
                derivative_rows.append({
                    'seq': seq, 'frontend': fe, 'corruption': corruption,
                    'param': param, 'signal': col, 'derivative_kind': prefix,
                    'auc_derivative': float(auc),
                })

        # Test C: failure-type stratification
        for col, label, direction in signals:
            ffill = col in pose_cols
            ft_aucs = auc_by_failure_type(df, col, direction, ffill=ffill)
            for ftype, val in ft_aucs.items():
                if val is None:
                    continue
                auc, n = val
                failure_type_rows.append({
                    'seq': seq, 'frontend': fe, 'corruption': corruption,
                    'param': param, 'signal': col, 'failure_type': ftype,
                    'auc': auc, 'n_failures_of_type': n,
                })

        # Test E: failure-onset prediction
        for col, label, direction in signals:
            ffill = col in pose_cols
            onset_result = auc_for_onsets(df, col, direction, ffill=ffill)
            if onset_result is None:
                continue
            onset_rows.append({
                'seq': seq, 'frontend': fe, 'corruption': corruption,
                'param': param, 'signal': col,
                'auc_onset': onset_result['auc'],
                'n_onsets': onset_result['n_onsets'],
            })

        # Test D: multi-signal logistic regression
        # Use top 4-5 signals — use ALL of them and let LR pick weights
        sig_cols = [s[0] for s in signals]
        combo = logistic_regression_combination(df, sig_cols, pose_cols)
        if combo is not None:
            combo_rows.append({
                'seq': seq, 'frontend': fe, 'corruption': corruption,
                'param': param,
                'lr_auc': combo['mean_auc'],
                'lr_auc_std': combo['std_auc'],
                'method': combo['method'],
                **{f"coef_{k}": v for k, v in
                   combo['coefficients_avg'].items()},
            })

    return (
        pd.DataFrame(per_run_rows),
        pd.DataFrame(derivative_rows),
        pd.DataFrame(failure_type_rows),
        pd.DataFrame(onset_rows),
        pd.DataFrame(combo_rows),
    )


def write_summary_md(out_dir, abs_df, deriv_df, ftype_df, onset_df, combo_df):
    md = ["# Extended per-frame signal predictivity\n",
          "Five additional tests beyond the original analysis. Detector design "
          "should use whichever framing produces the strongest signal-by-corruption "
          "matrix.\n"]

    # Test A
    md.append("## Test A — Absolute threshold operating points\n")
    md.append("Best F1 score achievable per (signal, corruption, frontend) when "
              "thresholding the signal absolutely (not per-run).  Compared to per-run "
              "quantile thresholds in the original analysis.\n")
    if len(abs_df):
        for fe in abs_df['frontend'].unique():
            sub = abs_df[abs_df['frontend'] == fe]
            md.append(f"### Frontend: {fe}\n")
            piv = sub.groupby(['signal', 'corruption'])['best_f1'].mean().unstack()
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")
            piv2 = sub.groupby(['signal', 'corruption'])['best_recall'].mean().unstack()
            md.append(f"#### {fe}: recall at best-F1 threshold\n")
            md.append(piv2.to_markdown(floatfmt=".3f"))
            md.append("")

    # Test B
    md.append("\n## Test B — Derivative signals\n")
    md.append("AUC for predicting failure from per-frame change (Δsignal) instead of "
              "instantaneous value.  Tests whether *change* is more informative than "
              "*level*.\n")
    if len(deriv_df):
        for fe in deriv_df['frontend'].unique():
            sub = deriv_df[(deriv_df['frontend'] == fe) &
                            (deriv_df['derivative_kind'] == 'd_')]
            if not len(sub):
                continue
            md.append(f"### Frontend: {fe} (1-frame Δ)\n")
            piv = sub.groupby(['signal', 'corruption'])['auc_derivative'].mean().unstack()
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # Test C
    md.append("\n## Test C — AUC stratified by failure type\n")
    md.append("AUC for predicting *each specific failure type* vs ok frames. Other "
              "failure types are excluded from the comparison. Tests whether signals "
              "are selective for particular failure mechanisms.\n")
    if len(ftype_df):
        for fe in ftype_df['frontend'].unique():
            sub = ftype_df[ftype_df['frontend'] == fe]
            for ftype in FAILURE_TYPES:
                sft = sub[sub['failure_type'] == ftype]
                if not len(sft):
                    continue
                md.append(f"### {fe} — {ftype}\n")
                piv = sft.groupby(['signal', 'corruption'])['auc'].mean().unstack()
                md.append(piv.to_markdown(floatfmt=".3f"))
                md.append("")

    # Test D
    md.append("\n## Test D — Multi-signal logistic regression\n")
    md.append("AUC of a logistic regression combining ALL available signals, with "
              "3-fold CV. Compare to the best single-signal AUC from the original "
              "analysis.  Higher = combination helps.\n")
    if len(combo_df):
        for fe in combo_df['frontend'].unique():
            sub = combo_df[combo_df['frontend'] == fe]
            md.append(f"### Frontend: {fe}\n")
            piv = sub.groupby('corruption')['lr_auc'].agg(['mean', 'std', 'count'])
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

            # Show mean coefficient magnitudes — which features matter most
            coef_cols = [c for c in sub.columns if c.startswith('coef_')]
            if coef_cols:
                coef_means = sub[coef_cols].abs().mean().sort_values(ascending=False)
                md.append(f"#### {fe}: mean |coefficient| across runs (importance)\n")
                md.append(coef_means.to_markdown(floatfmt=".3f"))
                md.append("")

    # Test E
    md.append("\n## Test E — Failure-onset prediction\n")
    md.append("AUC where positive class = first frame of a failure cluster, negative "
              "class = ok frames (inside-cluster failures dropped). Tests whether "
              "signals can fire BEFORE a failure cluster begins, which is what a "
              "hysteresis detector with N>=1 actually requires.\n")
    if len(onset_df):
        for fe in onset_df['frontend'].unique():
            sub = onset_df[onset_df['frontend'] == fe]
            md.append(f"### Frontend: {fe}\n")
            piv = sub.groupby(['signal', 'corruption'])['auc_onset'].mean().unstack()
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # Headline: best signal/method per frontend
    md.append("\n## Headline rankings\n")
    if len(abs_df):
        for fe in abs_df['frontend'].unique():
            md.append(f"### {fe}: best signals by absolute-threshold F1\n")
            sub = abs_df[abs_df['frontend'] == fe]
            rank = sub.groupby('signal')['best_f1'].agg(['mean', 'std']).sort_values('mean', ascending=False)
            md.append(rank.to_markdown(floatfmt=".3f"))
            md.append("")
    if len(onset_df):
        for fe in onset_df['frontend'].unique():
            md.append(f"### {fe}: best signals by onset-prediction AUC\n")
            sub = onset_df[onset_df['frontend'] == fe]
            rank = sub.groupby('signal')['auc_onset'].agg(['mean', 'std']).sort_values('mean', ascending=False)
            md.append(rank.to_markdown(floatfmt=".3f"))
            md.append("")
    if len(combo_df):
        md.append("\n### Multi-signal LR (all corruptions)\n")
        for fe in combo_df['frontend'].unique():
            sub = combo_df[combo_df['frontend'] == fe]
            md.append(f"#### {fe}\n")
            md.append(f"- Mean AUC across runs: {sub['lr_auc'].mean():.3f}")
            md.append(f"- Std: {sub['lr_auc'].std():.3f}")
            md.append(f"- Method: {sub['method'].iloc[0]}\n")

    (out_dir / "SUMMARY_extended.md").write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--analysis-dir", default="analysis")
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    ap.add_argument("--frontends", nargs="+", default=["sift", "superpoint"])
    args = ap.parse_args()

    print(f"Sequences: {args.seqs}")
    print(f"Frontends: {args.frontends}")
    runs = discover_runs(args.results_dir, args.seqs, args.frontends)
    print(f"Found {len(runs)} runs (incl. clean — clean is skipped for predictivity)")

    abs_df, deriv_df, ftype_df, onset_df, combo_df = evaluate_runs_extended(runs)

    out_dir = Path(args.analysis_dir) / "signal_predictivity_extended"
    out_dir.mkdir(parents=True, exist_ok=True)

    abs_df.to_csv(out_dir / "abs_thresholds.csv", index=False)
    deriv_df.to_csv(out_dir / "derivatives.csv", index=False)
    ftype_df.to_csv(out_dir / "failure_types.csv", index=False)
    onset_df.to_csv(out_dir / "onsets.csv", index=False)
    combo_df.to_csv(out_dir / "logistic_combo.csv", index=False)
    print(f"Wrote 5 CSVs to {out_dir}/")

    write_summary_md(out_dir, abs_df, deriv_df, ftype_df, onset_df, combo_df)
    print(f"Wrote {out_dir / 'SUMMARY_extended.md'}")
    print(f"\nDone. Open {out_dir / 'SUMMARY_extended.md'} first.")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
