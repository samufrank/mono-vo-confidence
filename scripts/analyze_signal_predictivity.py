#!/usr/bin/env python3
"""Per-frame confidence signal analysis (Phase 1 of detector design).

Purpose: answer the empirical question "do confidence signals predict frame-level
failure, and with how much lead time?"  Output drives the threshold and signal
choice for the hysteresis detector built in Phase 2.

For each (sequence, frontend, corruption) combo:
  1. Concatenate per-frame metrics across all severities for that combo
  2. Define a per-frame "failure" label from the status column
  3. For each candidate signal:
       a. Distribution of signal value on ok-frames vs failed-frames
       b. ROC curve and AUC (predict failure from signal value)
       c. Lead time: for each failed frame, how many frames earlier did
          the signal cross a threshold-of-interest?
  4. Aggregate output: per-signal AUC and lead-time stats per corruption

Run AFTER all sweeps are done. Reads only metrics.csv files; doesn't re-run
the pipeline.

Usage:
    # Default: all three sequences, both frontends
    python scripts/analyze_signal_predictivity.py

    # Specific subset
    python scripts/analyze_signal_predictivity.py --seqs hospital_Easy_P000
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_SEQS = [
    'hospital_Easy_P000',
    'neighborhood_Easy_P000',
    'japanesealley_Easy_P001',
]

# Signals to evaluate. Three groups:
#   common  — frontend-agnostic, computed for both SIFT and SP
#   sp_only — LightGlue internals
#   pose    — frontend-agnostic temporal pose signals
#
# Each entry: (column, label, direction).
# direction = 'low'  means LOW values predict failure (e.g. inlier count)
# direction = 'high' means HIGH values predict failure (e.g. t_dev)
SIGNALS_COMMON = [
    ('inliers',           'inlier count',            'low'),
    ('inlier_ratio',      'inlier ratio',            'low'),
    ('matches',           'match count',             'low'),
    ('match_entropy_4x4', 'match spatial entropy',   'low'),
]
SIGNALS_POSE = [
    ('pose_R_dev_deg',    'rotation deviation (deg)',     'high'),
    ('pose_t_dev_deg',    'translation dir deviation (deg)', 'high'),
]
SIGNALS_SP = [
    ('lg_score_mean',     'LG mean match score',     'low'),
    ('lg_score_p25',      'LG match score p25',      'low'),
    ('lg_frac_matched0',  'LG frac matched',         'low'),
    ('lg_match0_mean',    'LG composite match0',     'low'),
    ('lg_stop',           'LG stop layer',           'high'),
]


def discover_runs(results_dir, seqs, frontends):
    """Walk results dir for all (seq, frontend, corruption, param, metrics_csv) tuples."""
    found = []
    for seq in seqs:
        seq_dir = Path(results_dir) / seq
        if not seq_dir.exists():
            continue
        for fe in frontends:
            fe_dir = seq_dir / fe
            if not fe_dir.exists():
                continue
            for c_dir in fe_dir.iterdir():
                if not c_dir.is_dir():
                    continue
                if c_dir.name == 'clean':
                    found.append((seq, fe, 'clean', 0.0, c_dir / "metrics.csv"))
                    continue
                # Skip _prev and other non-corruption dirs
                if c_dir.name not in ('gaussian_blur', 'gaussian_noise',
                                      'brightness', 'shot_noise', 'contrast'):
                    continue
                for p_dir in c_dir.iterdir():
                    if not p_dir.is_dir():
                        continue
                    mp = p_dir / "metrics.csv"
                    if not mp.exists():
                        continue
                    # Param parsing — extract numeric suffix from subdir name
                    name = p_dir.name
                    digits = ''
                    for ch in reversed(name):
                        if ch.isdigit() or ch == '.':
                            digits = ch + digits
                        else:
                            break
                    try:
                        param = float(digits) if digits else 0.0
                    except ValueError:
                        param = 0.0
                    found.append((seq, fe, c_dir.name, param, mp))
    return found


def load_run(meta):
    seq, fe, corruption, param, csv_path = meta
    df = pd.read_csv(csv_path)
    df['seq'] = seq
    df['frontend'] = fe
    df['corruption'] = corruption
    df['param'] = param
    return df


def _safe_numeric(s):
    return pd.to_numeric(s, errors='coerce')


def signal_distribution_stats(df, signal_col, status_col='status'):
    """Compare signal distribution on ok vs failed frames."""
    if signal_col not in df.columns:
        return None
    s = _safe_numeric(df[signal_col])
    valid = s.notna() & df[status_col].notna()
    df = df[valid]
    s = s[valid]
    if len(df) < 20:
        return None
    ok_mask = df[status_col] == 'ok'
    fail_mask = ~ok_mask
    n_ok = int(ok_mask.sum())
    n_fail = int(fail_mask.sum())
    if n_ok < 5 or n_fail < 5:
        return None
    s_ok = s[ok_mask].values
    s_fail = s[fail_mask].values
    return {
        'n_ok': n_ok,
        'n_fail': n_fail,
        'ok_mean':    float(np.mean(s_ok)),
        'ok_median':  float(np.median(s_ok)),
        'ok_std':     float(np.std(s_ok)),
        'fail_mean':  float(np.mean(s_fail)),
        'fail_median':float(np.median(s_fail)),
        'fail_std':   float(np.std(s_fail)),
    }


def roc_auc(y_true, y_score):
    """Manual ROC and AUC. y_true is 1 for failure, 0 for ok.
    y_score is the signal value where higher = MORE likely to be failure
    (caller flips the sign for 'low' direction signals).
    Returns (fpr_array, tpr_array, auc).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    valid = ~np.isnan(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]
    if len(y_true) < 2 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return np.array([0, 1]), np.array([0, 1]), 0.5
    order = np.argsort(-y_score)  # descending
    y_true = y_true[order]
    P = y_true.sum()
    N = len(y_true) - P
    tps = np.cumsum(y_true)
    fps = np.cumsum(1 - y_true)
    tpr = tps / P
    fpr = fps / N
    tpr = np.concatenate(([0.0], tpr, [1.0]))
    fpr = np.concatenate(([0.0], fpr, [1.0]))
    # NumPy 2.0 renamed trapz -> trapezoid; support both
    _trap = getattr(np, 'trapezoid', None) or np.trapz
    auc = float(_trap(tpr, fpr))
    return fpr, tpr, auc


def signal_to_failure_score(values, direction, forward_fill_sentinels=False):
    """Convert raw signal to a 'failure-likelihood' score.
    For low-direction signals, low values mean higher failure risk → flip sign.
    For high-direction signals, score = value.

    For pose temporal signals, the pipeline only updates the buffer on ok frames,
    so failed frames have a -1 sentinel. To answer 'did the signal fire before
    this failure', we forward-fill the last valid value across failed frames.
    """
    arr = np.asarray(values, dtype=float)
    # -1 is the pose temporal "buffer not full yet OR not updated this frame" sentinel
    arr = np.where(arr == -1.0, np.nan, arr)
    if forward_fill_sentinels:
        # Forward-fill NaNs (i.e. carry last valid value forward)
        s = pd.Series(arr).ffill()
        arr = s.values
    if direction == 'low':
        return -arr
    else:
        return arr


def lead_time_per_failure(df, signal_col, direction, threshold_pct=0.20,
                           forward_fill_sentinels=False):
    """For each failed frame, measure two things:

    1. lead = number of frames the signal had been continuously above the
       'concerning' threshold, immediately preceding this failure. This is
       the persistence-based lead time that a hysteresis detector with N
       consecutive frames would actually trigger on.

    2. caught = whether the signal was 'concerning' at the failure frame
       itself (i.e. the detector would have been able to fire).

    Threshold is set adaptively per run as the (1 - threshold_pct) quantile
    of the signal-failure-score on this run.

    Returns a dict with stats. Lead = 0 means signal was concerning ONLY at
    the failure frame; lead = N means signal was concerning for N-1 frames
    leading up AND at the failure frame; lead < 0 means signal was NOT
    concerning at the failure frame (caught = False).
    """
    if signal_col not in df.columns:
        return None
    df = df.sort_values('frame').reset_index(drop=True)
    sigvals = _safe_numeric(df[signal_col]).values
    statuses = df['status'].values

    score = signal_to_failure_score(sigvals, direction,
                                    forward_fill_sentinels=forward_fill_sentinels)
    valid = ~np.isnan(score)
    if valid.sum() < 10:
        return None
    thr = float(np.quantile(score[valid], 1 - threshold_pct))

    # Mark frames as concerning if score >= thr (and valid).
    concerning = (score >= thr) & valid

    leads = []
    caught_flags = []
    for i, st in enumerate(statuses):
        if st == 'ok':
            continue
        if not concerning[i]:
            # Signal not concerning at the failure frame — undetected
            leads.append(-1)
            caught_flags.append(False)
            continue
        # Walk backwards while concerning is True; count contiguous run length
        run = 1
        j = i - 1
        while j >= 0 and concerning[j]:
            run += 1
            j -= 1
        # lead = how many frames BEFORE the failure the signal was already
        # concerning. So if the run is just the failure frame itself, lead = 0.
        leads.append(run - 1)
        caught_flags.append(True)

    leads = np.array(leads, dtype=int)
    caught_flags = np.array(caught_flags, dtype=bool)
    n_failures = len(leads)
    if n_failures == 0:
        return None
    n_caught = int(caught_flags.sum())
    caught_leads = leads[caught_flags]
    return {
        'threshold_pct': threshold_pct,
        'threshold_value_score': thr,
        'n_failures': n_failures,
        'n_caught': n_caught,
        'recall': float(n_caught / n_failures),
        'lead_mean':   float(caught_leads.mean()) if len(caught_leads) else None,
        'lead_median': float(np.median(caught_leads)) if len(caught_leads) else None,
        'lead_p25':    float(np.percentile(caught_leads, 25)) if len(caught_leads) else None,
        'lead_p75':    float(np.percentile(caught_leads, 75)) if len(caught_leads) else None,
        'lead_max':    int(caught_leads.max()) if len(caught_leads) else None,
        'frac_zero_lead': float((caught_leads == 0).sum() / len(caught_leads))
                          if len(caught_leads) else None,
    }


def evaluate_run(df, signals):
    """Run the three analyses (distribution stats, AUC, lead time) for
    every signal in `signals` over a single run's metrics."""
    results = {}
    df = df.copy()
    df['failure'] = (df['status'] != 'ok').astype(int)

    for col, label, direction in signals:
        entry = {'label': label, 'direction': direction}

        dist = signal_distribution_stats(df, col)
        entry['dist'] = dist

        # Forward-fill sentinels for pose temporal signals so failed frames
        # inherit the last valid pose-dev value from preceding ok frames.
        ffill = col.startswith('pose_')

        # AUC: y_true = failure (1) or ok (0), score = failure-likelihood
        y_true = df['failure'].values
        sigvals = _safe_numeric(df[col]).values
        score = signal_to_failure_score(sigvals, direction,
                                        forward_fill_sentinels=ffill)
        valid = ~np.isnan(score)
        if valid.sum() >= 20 and y_true[valid].sum() > 0 and y_true[valid].sum() < valid.sum():
            _, _, auc = roc_auc(y_true[valid], score[valid])
            entry['auc'] = float(auc)
        else:
            entry['auc'] = None

        entry['lead'] = lead_time_per_failure(df, col, direction,
                                              forward_fill_sentinels=ffill)
        results[col] = entry
    return results


def aggregate_to_table(records):
    """Flatten the nested results into a tidy DataFrame."""
    rows = []
    for r in records:
        for sig_col, payload in r['signals'].items():
            row = {
                'seq': r['seq'],
                'frontend': r['frontend'],
                'corruption': r['corruption'],
                'param': r['param'],
                'failure_rate': r['failure_rate'],
                'n_frames': r['n_frames'],
                'signal': sig_col,
                'signal_label': payload.get('label'),
                'direction': payload.get('direction'),
                'auc': payload.get('auc'),
            }
            d = payload.get('dist')
            if d:
                row['ok_median'] = d['ok_median']
                row['fail_median'] = d['fail_median']
                row['ok_mean'] = d['ok_mean']
                row['fail_mean'] = d['fail_mean']
                row['n_ok'] = d['n_ok']
                row['n_fail'] = d['n_fail']
            ld = payload.get('lead')
            if ld:
                row['lead_recall'] = ld['recall']
                row['lead_mean'] = ld['lead_mean']
                row['lead_median'] = ld['lead_median']
                row['frac_zero_lead'] = ld['frac_zero_lead']
            rows.append(row)
    return pd.DataFrame(rows)


def make_plots(table, out_dir):
    """A small set of focused plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plotted = []

    # Plot 1: AUC heatmap-style — for each frontend, AUC by signal x corruption
    # (averaged across params and sequences).
    for fe in table['frontend'].unique():
        sub = table[table['frontend'] == fe]
        if sub['auc'].notna().sum() == 0:
            continue
        # Average AUC over (signal, corruption), restrict to non-clean
        sub2 = sub[sub['corruption'] != 'clean']
        pivot = sub2.groupby(['signal', 'corruption'])['auc'].mean().unstack()
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 1.5 + 0.5 * len(pivot)))
        im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn',
                       vmin=0.5, vmax=1.0)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=20, ha='right')
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"AUC for failure prediction — {fe}\n"
                     f"(frame-level, averaged over severities and sequences)")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                            color='black' if v > 0.7 else 'white', fontsize=9)
        fig.colorbar(im, ax=ax, label='AUC (0.5=chance, 1.0=perfect)')
        fig.tight_layout()
        path = out_dir / f"auc_heatmap_{fe}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        plotted.append(path)

    # Plot 2: Lead-time medians per signal per corruption (bar groups)
    for fe in table['frontend'].unique():
        sub = table[(table['frontend'] == fe) &
                    (table['corruption'] != 'clean') &
                    (table['lead_median'].notna())]
        if not len(sub):
            continue
        pivot = sub.groupby(['signal', 'corruption'])['lead_median'].mean().unstack()
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 1.5 + 0.5 * len(pivot)))
        im = ax.imshow(pivot.values, aspect='auto', cmap='Blues')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=20, ha='right')
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"Median lead time (frames) before failure — {fe}\n"
                     f"signal first crossed concerning threshold this many frames before fail")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.1f}", ha='center', va='center', fontsize=9)
        fig.colorbar(im, ax=ax, label='lead frames (higher=earlier warning)')
        fig.tight_layout()
        path = out_dir / f"lead_time_{fe}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        plotted.append(path)

    # Plot 3: For the strongest SP signal (highest mean AUC), histogram of
    # signal values on ok vs failed frames at moderate degradation.
    sp = table[(table['frontend'] == 'superpoint') &
               (table['corruption'] != 'clean') &
               (table['auc'].notna())]
    if len(sp):
        best_signal = sp.groupby('signal')['auc'].mean().idxmax()
        plotted.append(("best_sp_signal", best_signal))

    return plotted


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
    print(f"Found {len(runs)} runs")
    if not runs:
        print("ERROR: no runs found")
        return 1

    records = []
    for meta in runs:
        seq, fe, corruption, param, csv_path = meta
        try:
            df = load_run(meta)
        except Exception as e:
            print(f"  [skip] {csv_path}: {e}")
            continue
        if 'status' not in df.columns:
            continue
        n = len(df)
        n_fail = int((df['status'] != 'ok').sum())
        signals = SIGNALS_COMMON + SIGNALS_POSE
        if fe == 'superpoint':
            signals = signals + SIGNALS_SP
        results = evaluate_run(df, signals)
        records.append({
            'seq': seq, 'frontend': fe, 'corruption': corruption,
            'param': param, 'n_frames': n,
            'failure_rate': n_fail / n if n else 0,
            'signals': results,
        })

    table = aggregate_to_table(records)
    out_dir = Path(args.analysis_dir) / "signal_predictivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "data.csv", index=False)
    print(f"Wrote {out_dir / 'data.csv'}  ({len(table)} rows)")

    plots_dir = out_dir / "plots"
    make_plots(table, plots_dir)
    print(f"Plots -> {plots_dir}")

    # Markdown summary: top signals per (frontend, corruption) by mean AUC
    md = ["# Per-frame signal predictivity\n",
          f"Sequences: {args.seqs}  |  Frontends: {args.frontends}",
          f"Total per-frame records evaluated: {sum(r['n_frames'] for r in records)}\n",
          "## Mean AUC per signal per corruption (across severities, sequences)\n",
          "AUC of 0.5 = signal at chance.  AUC of 1.0 = signal perfectly predicts.\n"]

    for fe in args.frontends:
        sub = table[(table['frontend'] == fe) & (table['corruption'] != 'clean')]
        if not len(sub):
            continue
        md.append(f"### Frontend: {fe}\n")
        pivot = sub.groupby(['signal', 'corruption'])['auc'].mean().unstack()
        md.append(pivot.to_markdown(floatfmt=".3f"))
        md.append("")

    md.append("\n## Mean lead time (frames) per signal per corruption\n")
    md.append("Lead time = consecutive frames the signal was 'concerning' (top-20% "
              "failure-score) immediately before failure.  0 = signal first concerning "
              "AT the failure frame; N = concerning for N frames before AND at failure.\n")
    for fe in args.frontends:
        sub = table[(table['frontend'] == fe) &
                    (table['corruption'] != 'clean') &
                    (table['lead_median'].notna())]
        if not len(sub):
            continue
        md.append(f"### Frontend: {fe}\n")
        pivot = sub.groupby(['signal', 'corruption'])['lead_median'].mean().unstack()
        md.append(pivot.to_markdown(floatfmt=".1f"))
        md.append("")

    md.append("\n## Detection recall per signal per corruption\n")
    md.append("Fraction of failed frames where the signal was 'concerning' AT the "
              "failure frame.  This is the upper bound on what a hysteresis detector "
              "with N=1 (no persistence requirement) could catch.\n")
    for fe in args.frontends:
        sub = table[(table['frontend'] == fe) &
                    (table['corruption'] != 'clean') &
                    (table['lead_recall'].notna())]
        if not len(sub):
            continue
        md.append(f"### Frontend: {fe}\n")
        pivot = sub.groupby(['signal', 'corruption'])['lead_recall'].mean().unstack()
        md.append(pivot.to_markdown(floatfmt=".2f"))
        md.append("")

    # Headline ranking: best signal overall per frontend by mean AUC across all
    # non-clean corruptions
    md.append("\n## Headline: best signal per frontend (mean AUC across all corruptions)\n")
    for fe in args.frontends:
        sub = table[(table['frontend'] == fe) & (table['corruption'] != 'clean')]
        if not len(sub):
            continue
        rank = (sub.groupby('signal')['auc'].agg(['mean', 'count', 'std'])
                .sort_values('mean', ascending=False))
        md.append(f"### Frontend: {fe}\n")
        md.append(rank.to_markdown(floatfmt=".3f"))
        md.append("")

    md_path = out_dir / "SUMMARY.md"
    md_path.write_text("\n".join(md))
    print(f"Wrote {md_path}")
    print(f"\nDone. Open {md_path} first.")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
