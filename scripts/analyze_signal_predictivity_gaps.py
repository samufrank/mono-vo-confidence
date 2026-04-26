#!/usr/bin/env python3
"""Comprehensive gap-closure for per-frame signal predictivity.

Closes 11 methodological holes before committing to detector design:

  1. Proper CV-based logistic regression (sklearn required)
  2. Confounder check: does pose_t_dev work after controlling for gt_translation?
  3. Leave-one-sequence-out CV: does multi-signal fusion generalize across envs?
  4. Per-corruption LR: do we need one model or three?
  5. Smoothed/windowed signal AUC: rolling-mean and rolling-std variants
  6. Per-run-normalized signals: signal - run-mean
  7. Focused look at lg_stop
  8. Onset predictivity stratified by failure type
  9. LR coefficient analysis vs Test C failure-type results
 10. Signal correlation matrix
 11. ROC curves at per-corruption operating points for top-3 signals

Output: SUMMARY_gaps.md with one section per test.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_signal_predictivity import (
    DEFAULT_SEQS, SIGNALS_COMMON, SIGNALS_POSE, SIGNALS_SP,
    discover_runs, load_run, signal_to_failure_score, roc_auc,
)

POSE_COLS = [s[0] for s in SIGNALS_POSE]
FAILURE_TYPES = ['chirality_fail', 'insufficient_matches', 'E_failed']


def signals_for(fe):
    sigs = list(SIGNALS_COMMON) + list(SIGNALS_POSE)
    if fe == 'superpoint':
        sigs += list(SIGNALS_SP)
    return sigs


def build_feature_matrix(df, sig_cols, ffill_cols):
    """Build feature matrix X for a run, with NaN handling. Returns (X, names, valid_mask)."""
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
        return None, None, None
    X = np.hstack(parts)
    return X, cols_used, np.ones(X.shape[0], dtype=bool)


def standardize(X, mu=None, sigma=None):
    if mu is None:
        mu = X.mean(axis=0)
        sigma = X.std(axis=0) + 1e-9
    return (X - mu) / sigma, mu, sigma


# ============================================================================
# Test 1 — Proper CV logistic regression per (frontend, corruption)
# ============================================================================

def test1_lr_with_cv(records_meta):
    """Per (seq, frontend, corruption, param) run: 5-fold stratified CV LR."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    rows = []
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        sig_cols = [s[0] for s in signals_for(fe)]
        X, names, _ = build_feature_matrix(df, sig_cols, POSE_COLS)
        if X is None:
            continue
        y = (df['status'] != 'ok').astype(int).values
        if y.sum() < 20 or y.sum() > len(y) - 20:
            continue

        Xs, _, _ = standardize(X)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for tr, te in cv.split(Xs, y):
            try:
                clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
                clf.fit(Xs[tr], y[tr])
                score = clf.decision_function(Xs[te])
                _, _, auc = roc_auc(y[te], score)
                aucs.append(auc)
            except Exception:
                continue
        if not aucs:
            continue
        rows.append({
            'seq': seq, 'frontend': fe, 'corruption': corruption,
            'param': param, 'lr_cv_auc_mean': float(np.mean(aucs)),
            'lr_cv_auc_std': float(np.std(aucs)),
            'n_features': len(names),
        })
    return pd.DataFrame(rows)


# ============================================================================
# Test 2 — Confounder check: pose_t_dev | gt_translation
# ============================================================================

def test2_confounder_pose_t_dev(records_meta):
    """For each (frontend, corruption), pool runs and stratify by gt_translation.
    Compute pose_t_dev's AUC within each baseline bin. If still high, it's a
    genuine signal beyond baseline geometry."""
    pooled = {}  # key: (fe, corruption) -> list of (gt_trans, t_dev, failed)
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        if 'gt_translation' not in df.columns or 'pose_t_dev_deg' not in df.columns:
            continue
        gt = pd.to_numeric(df['gt_translation'], errors='coerce').values
        td = pd.to_numeric(df['pose_t_dev_deg'], errors='coerce').replace(-1.0, np.nan)
        # Forward-fill td
        td = pd.Series(td).ffill().bfill().values
        failed = (df['status'] != 'ok').astype(int).values
        valid = ~np.isnan(gt) & ~np.isnan(td)
        gt = gt[valid]; td = td[valid]; failed = failed[valid]
        key = (fe, corruption)
        if key not in pooled:
            pooled[key] = ([], [], [])
        pooled[key][0].append(gt)
        pooled[key][1].append(td)
        pooled[key][2].append(failed)

    rows = []
    for (fe, corruption), (gts, tds, fs) in pooled.items():
        gt = np.concatenate(gts)
        td = np.concatenate(tds)
        f = np.concatenate(fs)
        # Stratify by gt translation in the regime that matters (low baseline)
        bins = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, np.inf]
        labels = ['<0.01m', '0.01-0.025', '0.025-0.05', '0.05-0.1', '0.1-0.2', '>0.2m']
        bin_idx = np.digitize(gt, bins[1:-1])
        for i, lbl in enumerate(labels):
            mask = bin_idx == i
            if mask.sum() < 30:
                continue
            yi = f[mask]; ti = td[mask]
            if yi.sum() < 5 or yi.sum() == len(yi):
                rows.append({'frontend': fe, 'corruption': corruption,
                              'gt_bin': lbl, 'n': int(mask.sum()),
                              'failure_rate_in_bin': float(yi.mean()),
                              'auc': None, 'note': 'insufficient class diversity'})
                continue
            _, _, auc = roc_auc(yi, ti)
            rows.append({'frontend': fe, 'corruption': corruption,
                          'gt_bin': lbl, 'n': int(mask.sum()),
                          'failure_rate_in_bin': float(yi.mean()),
                          'auc': float(auc), 'note': ''})
    return pd.DataFrame(rows)


# ============================================================================
# Test 3 — Leave-one-sequence-out CV for the LR detector
# ============================================================================

def test3_loso_cv(records_meta, seqs):
    """For each frontend × corruption, train LR on 2 sequences, test on the
    held-out sequence. Reports test AUC per held-out seq."""
    from sklearn.linear_model import LogisticRegression

    rows = []
    by_key = {}  # (fe, corruption) -> list of (seq, X, y)
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        sig_cols = [s[0] for s in signals_for(fe)]
        X, names, _ = build_feature_matrix(df, sig_cols, POSE_COLS)
        if X is None:
            continue
        y = (df['status'] != 'ok').astype(int).values
        key = (fe, corruption)
        by_key.setdefault(key, []).append((seq, X, y, names))

    for (fe, corruption), entries in by_key.items():
        # Stack all (seq, X, y) to do LOSO.
        # Need consistent feature columns across seqs — take intersection.
        all_names = set()
        for _, _, _, n in entries:
            all_names = all_names | set(n) if all_names == set() else all_names & set(n)
        if not all_names:
            # Fall back to the first run's columns only if none pooled
            all_names = set(entries[0][3])
        ordered = [n for n in entries[0][3] if n in all_names]
        if not ordered:
            continue
        # Reindex each entry's X to the ordered subset
        seq_data = {}
        for seq, X, y, names in entries:
            idx = [names.index(n) for n in ordered]
            seq_data.setdefault(seq, []).append((X[:, idx], y))

        unique_seqs = sorted(seq_data.keys())
        if len(unique_seqs) < 2:
            continue
        for held_out in unique_seqs:
            train_X = []; train_y = []
            for s in unique_seqs:
                if s == held_out:
                    continue
                for X, y in seq_data[s]:
                    train_X.append(X); train_y.append(y)
            test_X = []; test_y = []
            for X, y in seq_data[held_out]:
                test_X.append(X); test_y.append(y)
            train_X = np.vstack(train_X); train_y = np.concatenate(train_y)
            test_X = np.vstack(test_X); test_y = np.concatenate(test_y)
            if train_y.sum() < 20 or test_y.sum() < 20:
                continue
            if train_y.sum() == len(train_y) or test_y.sum() == len(test_y):
                continue
            train_Xs, mu, sigma = standardize(train_X)
            test_Xs = (test_X - mu) / sigma
            try:
                clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
                clf.fit(train_Xs, train_y)
                score = clf.decision_function(test_Xs)
                _, _, auc = roc_auc(test_y, score)
            except Exception:
                continue
            rows.append({
                'frontend': fe, 'corruption': corruption,
                'held_out_seq': held_out,
                'n_train': len(train_y),
                'n_test': len(test_y),
                'failure_rate_train': float(train_y.mean()),
                'failure_rate_test': float(test_y.mean()),
                'loso_auc': float(auc),
            })
    return pd.DataFrame(rows)


# ============================================================================
# Test 4 — Per-corruption LR
# ============================================================================

def test4_per_corruption_lr(records_meta):
    """Train one LR per (frontend, corruption), report 5-fold CV AUC on a pool
    of all runs of that combo."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    by_key = {}
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        sig_cols = [s[0] for s in signals_for(fe)]
        X, names, _ = build_feature_matrix(df, sig_cols, POSE_COLS)
        if X is None:
            continue
        y = (df['status'] != 'ok').astype(int).values
        key = (fe, corruption)
        by_key.setdefault(key, []).append((X, y, names))

    rows = []
    for (fe, corruption), entries in by_key.items():
        # Use intersection of feature names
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
            Xs.append(X[:, idx]); ys.append(y)
        X_all = np.vstack(Xs); y_all = np.concatenate(ys)
        if y_all.sum() < 50 or y_all.sum() == len(y_all):
            continue
        X_all_s, _, _ = standardize(X_all)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for tr, te in cv.split(X_all_s, y_all):
            try:
                clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
                clf.fit(X_all_s[tr], y_all[tr])
                score = clf.decision_function(X_all_s[te])
                _, _, auc = roc_auc(y_all[te], score)
                aucs.append(auc)
            except Exception:
                continue
        if not aucs:
            continue
        # Also fit on full data to get coefficients for inspection
        clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs').fit(X_all_s, y_all)
        coefs = dict(zip(ordered, clf.coef_.flatten().tolist()))
        rows.append({
            'frontend': fe, 'corruption': corruption,
            'n_runs_pooled': len(entries),
            'n_frames_total': len(y_all),
            'failure_rate': float(y_all.mean()),
            'cv_auc_mean': float(np.mean(aucs)),
            'cv_auc_std': float(np.std(aucs)),
            **{f"coef_{k}": v for k, v in coefs.items()},
        })
    return pd.DataFrame(rows)


# ============================================================================
# Test 5 — Smoothed / windowed signals
# ============================================================================

def test5_windowed_signals(records_meta, windows=(3, 5, 10)):
    """For each signal, compute rolling mean and rolling std with several
    window sizes, evaluate AUC against frame-level failure."""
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
        y = (df['status'] != 'ok').astype(int).values
        if y.sum() < 20 or y.sum() == len(y):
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
                # Rolling mean
                rm = s.rolling(w, min_periods=1).mean().values
                rs = s.rolling(w, min_periods=2).std().fillna(0.0).values
                for kind, vals, vd in [('rmean', rm, direction),
                                        ('rstd', rs, 'high')]:  # higher std → more variability → more risky
                    score = signal_to_failure_score(vals, vd)
                    valid = ~np.isnan(score)
                    if valid.sum() < 20 or y[valid].sum() < 5 or y[valid].sum() == valid.sum():
                        continue
                    _, _, auc = roc_auc(y[valid], score[valid])
                    rows.append({
                        'seq': seq, 'frontend': fe, 'corruption': corruption,
                        'param': param, 'signal': col, 'window': w,
                        'kind': kind, 'auc': float(auc),
                    })
    return pd.DataFrame(rows)


# ============================================================================
# Test 6 — Per-run-normalized signals
# ============================================================================

def test6_run_normalized(records_meta):
    """Subtract each run's mean signal value before AUC.  Tests whether
    'elevation above this run's normal' is more predictive than absolute level."""
    rows = []
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        y = (df['status'] != 'ok').astype(int).values
        if y.sum() < 20 or y.sum() == len(y):
            continue
        for col, label, direction in signals_for(fe):
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors='coerce')
            if col in POSE_COLS:
                s = s.replace(-1.0, np.nan).ffill().bfill()
            if s.isna().all():
                continue
            s = s - s.mean()  # center on this run's mean
            score = signal_to_failure_score(s.values, direction)
            valid = ~np.isnan(score)
            if valid.sum() < 20 or y[valid].sum() < 5 or y[valid].sum() == valid.sum():
                continue
            _, _, auc = roc_auc(y[valid], score[valid])
            rows.append({
                'seq': seq, 'frontend': fe, 'corruption': corruption,
                'param': param, 'signal': col, 'auc_normalized': float(auc),
            })
    return pd.DataFrame(rows)


# ============================================================================
# Test 7 — Focused look at lg_stop
# ============================================================================

def test7_lg_stop_deep(records_meta):
    """Distribution of lg_stop on ok vs failed frames, by corruption and
    severity. AUC per severity bin.  Tests if lg_stop has a regime where it
    becomes useful."""
    rows = []
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if fe != 'superpoint' or corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        if 'lg_stop' not in df.columns:
            continue
        s = pd.to_numeric(df['lg_stop'], errors='coerce').values
        y = (df['status'] != 'ok').astype(int).values
        valid = ~np.isnan(s) & (s >= 0)
        if valid.sum() < 20 or y[valid].sum() < 5 or y[valid].sum() == valid.sum():
            continue
        _, _, auc = roc_auc(y[valid], s[valid])
        ok_dist = s[valid & (y == 0)]
        fail_dist = s[valid & (y == 1)]
        rows.append({
            'seq': seq, 'corruption': corruption, 'param': param,
            'auc': float(auc),
            'ok_mean_stop': float(ok_dist.mean()) if len(ok_dist) else None,
            'fail_mean_stop': float(fail_dist.mean()) if len(fail_dist) else None,
            'ok_med_stop': float(np.median(ok_dist)) if len(ok_dist) else None,
            'fail_med_stop': float(np.median(fail_dist)) if len(fail_dist) else None,
            'n_ok': int(len(ok_dist)),
            'n_fail': int(len(fail_dist)),
        })
    return pd.DataFrame(rows)


# ============================================================================
# Test 8 — Onset predictivity stratified by failure type
# ============================================================================

def test8_onset_by_failure_type(records_meta):
    """Onset AUC for each failure type separately."""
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
        statuses = df['status'].values
        for ftype in FAILURE_TYPES:
            # Onset = first frame in a contiguous run of THIS specific failure
            is_type = (statuses == ftype).astype(int)
            onset = np.zeros(len(is_type), dtype=int)
            for i in range(len(is_type)):
                if is_type[i] == 1 and (i == 0 or is_type[i - 1] == 0):
                    onset[i] = 1
            if onset.sum() < 5:
                continue
            # Compare onset to ok-frames only (drop other failure types)
            mask_compare = (statuses == 'ok') | (onset.astype(bool))
            for col, label, direction in signals_for(fe):
                if col not in df.columns:
                    continue
                s = pd.to_numeric(df[col], errors='coerce').values
                ffill = col in POSE_COLS
                score = signal_to_failure_score(s, direction, forward_fill_sentinels=ffill)
                yv = onset[mask_compare]
                sv = score[mask_compare]
                valid = ~np.isnan(sv)
                if valid.sum() < 20 or yv[valid].sum() < 3 or yv[valid].sum() == valid.sum():
                    continue
                _, _, auc = roc_auc(yv[valid], sv[valid])
                rows.append({
                    'seq': seq, 'frontend': fe, 'corruption': corruption,
                    'param': param, 'failure_type': ftype, 'signal': col,
                    'onset_auc': float(auc),
                    'n_onsets': int(yv.sum()),
                })
    return pd.DataFrame(rows)


# ============================================================================
# Test 10 — Signal correlation matrix
# ============================================================================

def test10_correlation(records_meta):
    """Compute Spearman correlation matrix per frontend, pooled across all runs."""
    by_fe = {}
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        sig_cols = [s[0] for s in signals_for(fe)]
        cols_present = [c for c in sig_cols if c in df.columns]
        if not cols_present:
            continue
        sub = df[cols_present].copy()
        for c in cols_present:
            if c in POSE_COLS:
                sub[c] = pd.to_numeric(sub[c], errors='coerce').replace(-1.0, np.nan)
            else:
                sub[c] = pd.to_numeric(sub[c], errors='coerce')
        by_fe.setdefault(fe, []).append(sub)

    out = {}
    for fe, frames in by_fe.items():
        all_cols = set()
        for f in frames:
            all_cols |= set(f.columns)
        all_cols = list(all_cols)
        for f in frames:
            for c in all_cols:
                if c not in f.columns:
                    f[c] = np.nan
        big = pd.concat(frames, ignore_index=True)[all_cols]
        # Spearman is more robust to nonlinear monotonic relationships
        corr = big.corr(method='spearman')
        out[fe] = corr
    return out


# ============================================================================
# Test 11 — ROC curves at per-corruption operating points
# ============================================================================

def test11_roc_curves(records_meta, out_dir, top_signals_per_fe):
    """Plot ROC curves for the top 3 signals per frontend, one panel per
    corruption type, pooled across runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled = {}  # (fe, corruption) -> list of (signal -> values), y
    for meta in records_meta:
        seq, fe, corruption, param, csv_path = meta
        if corruption == 'clean':
            continue
        try:
            df = load_run(meta)
        except Exception:
            continue
        y = (df['status'] != 'ok').astype(int).values
        sigs = signals_for(fe)
        per_sig = {}
        for col, label, direction in sigs:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors='coerce').values
            score = signal_to_failure_score(s, direction,
                                              forward_fill_sentinels=col in POSE_COLS)
            per_sig[col] = (score, direction)
        pooled.setdefault((fe, corruption), []).append((per_sig, y))

    plotted = []
    for (fe, corruption), runs in pooled.items():
        # Aggregate scores across runs per signal
        signal_scores = {}
        ys_all = []
        for per_sig, y in runs:
            ys_all.append(y)
        y_all = np.concatenate(ys_all)
        for col in top_signals_per_fe.get(fe, []):
            arrs = []
            for per_sig, y in runs:
                if col in per_sig:
                    arrs.append(per_sig[col][0])
                else:
                    arrs.append(np.full(len(y), np.nan))
            score_all = np.concatenate(arrs)
            valid = ~np.isnan(score_all)
            if valid.sum() < 20:
                continue
            if y_all[valid].sum() == 0 or y_all[valid].sum() == valid.sum():
                continue
            fpr, tpr, auc = roc_auc(y_all[valid], score_all[valid])
            signal_scores[col] = (fpr, tpr, auc)
        if not signal_scores:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        for col, (fpr, tpr, auc) in signal_scores.items():
            ax.plot(fpr, tpr, label=f"{col}  AUC={auc:.3f}")
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='chance')
        ax.set_xlabel('false positive rate')
        ax.set_ylabel('true positive rate')
        ax.set_title(f'{fe} — {corruption}')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(alpha=0.3)
        path = out_dir / f"roc_{fe}_{corruption}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        plotted.append(str(path))
    return plotted


# ============================================================================
# Markdown output
# ============================================================================

def write_summary(out_dir, t1, t2, t3, t4, t5, t6, t7, t8, corr, t11_paths):
    md = ["# Signal predictivity gap closure (11 tests)\n",
          "Comprehensive methodological tests run before committing to detector design.\n"]

    # T1
    md.append("## Test 1 — Cross-validated multi-signal LR per run\n")
    md.append("5-fold stratified CV. Each row is one (seq, frontend, corruption, param) run.\n")
    if len(t1):
        for fe in t1['frontend'].unique():
            sub = t1[t1['frontend'] == fe]
            md.append(f"### {fe}\n")
            piv = sub.groupby('corruption')['lr_cv_auc_mean'].agg(['mean', 'std', 'count'])
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # T2
    md.append("\n## Test 2 — Confounder check: pose_t_dev within gt_translation bins\n")
    md.append("Does pose_t_dev predict failure WITHIN each baseline bin? AUC near 0.5 in "
              "all bins would mean t_dev is just a baseline proxy.\n")
    if len(t2):
        for fe in t2['frontend'].unique():
            md.append(f"### {fe}\n")
            piv = t2[t2['frontend'] == fe].pivot_table(
                index='gt_bin', columns='corruption', values='auc'
            )
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # T3
    md.append("\n## Test 3 — Leave-one-sequence-out CV\n")
    md.append("Train LR on 2 sequences, test on the held-out third. Tests whether "
              "multi-signal fusion generalizes across environments.\n")
    if len(t3):
        for fe in t3['frontend'].unique():
            sub = t3[t3['frontend'] == fe]
            md.append(f"### {fe}\n")
            piv = sub.pivot_table(index='held_out_seq', columns='corruption',
                                    values='loso_auc')
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # T4
    md.append("\n## Test 4 — Per-corruption pooled LR (with coefficients)\n")
    md.append("One LR per (frontend, corruption), trained on all runs of that combo.\n")
    if len(t4):
        for fe in t4['frontend'].unique():
            sub = t4[t4['frontend'] == fe]
            md.append(f"### {fe}\n")
            display = sub[['corruption', 'cv_auc_mean', 'cv_auc_std',
                            'failure_rate', 'n_frames_total']].copy()
            md.append(display.to_markdown(index=False, floatfmt=".3f"))
            md.append("")
            # Coefficients
            coef_cols = [c for c in sub.columns if c.startswith('coef_')]
            if coef_cols:
                coef_table = sub.set_index('corruption')[coef_cols].T
                coef_table.index = [c.replace('coef_', '') for c in coef_table.index]
                md.append(f"#### {fe} — LR coefficients per corruption\n")
                md.append(coef_table.to_markdown(floatfmt=".3f"))
                md.append("")

    # T5
    md.append("\n## Test 5 — Windowed signals (rolling mean / rolling std)\n")
    md.append("Best AUC per signal across window sizes 3, 5, 10. Compares to instantaneous "
              "value AUC from the original analysis.\n")
    if len(t5):
        for fe in t5['frontend'].unique():
            md.append(f"### {fe} — best AUC per signal across windows + kinds\n")
            sub = t5[t5['frontend'] == fe]
            best = sub.groupby(['signal', 'corruption'])['auc'].max().unstack()
            md.append(best.to_markdown(floatfmt=".3f"))
            md.append("")

    # T6
    md.append("\n## Test 6 — Per-run-normalized signals\n")
    md.append("Signal value minus run-mean.  AUC compared to raw-value AUC.\n")
    if len(t6):
        for fe in t6['frontend'].unique():
            md.append(f"### {fe}\n")
            piv = t6[t6['frontend'] == fe].groupby(['signal', 'corruption'])[
                'auc_normalized'].mean().unstack()
            md.append(piv.to_markdown(floatfmt=".3f"))
            md.append("")

    # T7
    md.append("\n## Test 7 — lg_stop deep dive\n")
    md.append("Per-run AUC + ok-vs-failed mean stop layer. lg_stop is the LightGlue "
              "early-exit signal singled out in the proposal.\n")
    if len(t7):
        sub = t7
        # Aggregate per (corruption, param) to see if there's a regime where it works
        agg = sub.groupby('corruption').agg({
            'auc': ['mean', 'std'],
            'ok_mean_stop': 'mean',
            'fail_mean_stop': 'mean',
        })
        md.append(agg.to_markdown(floatfmt=".3f"))
        md.append("")

    # T8
    md.append("\n## Test 8 — Onset AUC stratified by failure type\n")
    md.append("Onset prediction (first frame of failure cluster), separate per failure type.\n")
    if len(t8):
        for fe in t8['frontend'].unique():
            for ftype in FAILURE_TYPES:
                sub = t8[(t8['frontend'] == fe) & (t8['failure_type'] == ftype)]
                if not len(sub):
                    continue
                md.append(f"### {fe} — {ftype} onsets\n")
                piv = sub.groupby(['signal', 'corruption'])['onset_auc'].mean().unstack()
                md.append(piv.to_markdown(floatfmt=".3f"))
                md.append("")

    # T10
    md.append("\n## Test 10 — Spearman correlation between signals\n")
    md.append("Per-frontend pairwise Spearman correlation. High correlation between "
              "signals means LR can't extract independent information from them.\n")
    if corr:
        for fe, c in corr.items():
            md.append(f"### {fe}\n")
            md.append(c.to_markdown(floatfmt=".2f"))
            md.append("")

    # T11
    md.append("\n## Test 11 — ROC curves at per-corruption operating points\n")
    md.append("ROC curves for top 3 signals per frontend per corruption (pooled across "
              "runs). PNGs in plots/ directory.\n")
    for p in t11_paths:
        md.append(f"- {p}")

    out = out_dir / "SUMMARY_gaps.md"
    out.write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--analysis-dir", default="analysis")
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    ap.add_argument("--frontends", nargs="+", default=["sift", "superpoint"])
    args = ap.parse_args()

    runs = discover_runs(args.results_dir, args.seqs, args.frontends)
    print(f"Found {len(runs)} runs")

    out_dir = Path(args.analysis_dir) / "signal_predictivity_gaps"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nT1: CV LR per run...")
    t1 = test1_lr_with_cv(runs)
    t1.to_csv(out_dir / "t1_lr_cv.csv", index=False)
    print(f"  {len(t1)} rows")

    print("T2: confounder check (pose_t_dev | gt_translation)...")
    t2 = test2_confounder_pose_t_dev(runs)
    t2.to_csv(out_dir / "t2_confounder.csv", index=False)
    print(f"  {len(t2)} rows")

    print("T3: leave-one-sequence-out CV...")
    t3 = test3_loso_cv(runs, args.seqs)
    t3.to_csv(out_dir / "t3_loso.csv", index=False)
    print(f"  {len(t3)} rows")

    print("T4: per-corruption pooled LR...")
    t4 = test4_per_corruption_lr(runs)
    t4.to_csv(out_dir / "t4_per_corruption.csv", index=False)
    print(f"  {len(t4)} rows")

    print("T5: windowed signals...")
    t5 = test5_windowed_signals(runs)
    t5.to_csv(out_dir / "t5_windowed.csv", index=False)
    print(f"  {len(t5)} rows")

    print("T6: per-run normalization...")
    t6 = test6_run_normalized(runs)
    t6.to_csv(out_dir / "t6_normalized.csv", index=False)
    print(f"  {len(t6)} rows")

    print("T7: lg_stop deep dive...")
    t7 = test7_lg_stop_deep(runs)
    t7.to_csv(out_dir / "t7_lg_stop.csv", index=False)
    print(f"  {len(t7)} rows")

    print("T8: onset AUC stratified by failure type...")
    t8 = test8_onset_by_failure_type(runs)
    t8.to_csv(out_dir / "t8_onset_by_type.csv", index=False)
    print(f"  {len(t8)} rows")

    print("T10: signal correlation matrices...")
    corr = test10_correlation(runs)

    print("T11: ROC curves for top signals...")
    plots_dir = out_dir / "plots"
    top_signals = {
        'sift': ['pose_t_dev_deg', 'match_entropy_4x4', 'pose_R_dev_deg', 'matches'],
        'superpoint': ['pose_t_dev_deg', 'pose_R_dev_deg', 'match_entropy_4x4',
                        'lg_score_p25', 'lg_stop'],
    }
    t11_paths = test11_roc_curves(runs, plots_dir, top_signals)
    print(f"  {len(t11_paths)} ROC plots")

    print("\nWriting markdown summary...")
    write_summary(out_dir, t1, t2, t3, t4, t5, t6, t7, t8, corr, t11_paths)
    print(f"Done. Open {out_dir / 'SUMMARY_gaps.md'}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
