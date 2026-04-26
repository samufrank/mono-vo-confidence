#!/usr/bin/env python3
"""Unified degradation sweep runner.

Replaces run_sp_sweep.py. Takes --frontend {sift, superpoint} as a flag and
runs the full GRID for one (frontend, sequence) combo. Skips runs whose
summary.json already exists (resumable). Logs progress as JSONL.

Examples:

  # SP sweep on Hospital Easy P000, all corruptions:
  python scripts/run_sweep.py --env hospital --difficulty Easy --seq P000 --frontend superpoint

  # SIFT rerun on Hospital Easy P000, all corruptions, force overwrite:
  python scripts/run_sweep.py --env hospital --difficulty Easy --seq P000 --frontend sift --force

  # Both frontends, single corruption:
  for fe in sift superpoint; do
      python scripts/run_sweep.py --env neighborhood --difficulty Easy --seq P000 \\
          --frontend $fe --corruption gaussian_blur
  done

  # Dry-run preview:
  python scripts/run_sweep.py --env hospital --difficulty Easy --seq P000 --frontend sift --dry-run
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# Parameter grid — same values for both frontends so curves overlay.
GRID = {
    'gaussian_blur':  [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0,
                       2.25, 2.5, 2.75, 3.0, 4.0, 6.0],
    'gaussian_noise': [0.04, 0.08, 0.12, 0.18, 0.26, 0.38, 0.5],
    'brightness':     [0.8, 0.6, 0.4, 0.25, 0.1],
    # shot_noise / contrast not yet swept — add here when needed.
}

CORRUPTION_SHORT = {
    'gaussian_blur':  'blur',
    'gaussian_noise': 'noise',
    'shot_noise':     'shot',
    'brightness':     'bright',
    'contrast':       'ctr',
}


def run_subdir(corruption, param):
    short = CORRUPTION_SHORT.get(corruption, corruption)
    return f"{short}{param:g}"


def summary_path(results_dir, seq_tag, frontend, corruption, param):
    return (Path(results_dir) / seq_tag / frontend / corruption
            / run_subdir(corruption, param) / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--difficulty", required=True, choices=["Easy", "Hard"])
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frontend", required=True, choices=["sift", "superpoint"])
    ap.add_argument("--corruption", default=None,
                    help="Filter to one corruption (else all in GRID)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--pipeline", default="src/vo_pipeline.py")
    ap.add_argument("--include-clean", action="store_true",
                    help="Also run the clean baseline if it doesn't exist")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="Re-run even if summary.json exists")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Pass-through to pipeline (debugging only)")
    args = ap.parse_args()

    seq_tag = f"{args.env}_{args.difficulty}_{args.seq}"

    corruptions = [args.corruption] if args.corruption else list(GRID.keys())
    for c in corruptions:
        if c not in GRID:
            print(f"ERROR: no grid defined for corruption {c!r}. "
                  f"Known: {list(GRID.keys())}")
            return 1

    jobs = []

    if args.include_clean:
        clean_path = (Path(args.results_dir) / seq_tag / args.frontend
                      / "clean" / "summary.json")
        jobs.append({
            'corruption': None, 'param': None,
            'summary_path': clean_path,
            'done': clean_path.exists() and not args.force,
            'tag': "clean",
        })

    for corruption in corruptions:
        for param in GRID[corruption]:
            sp = summary_path(args.results_dir, seq_tag, args.frontend,
                              corruption, param)
            jobs.append({
                'corruption': corruption,
                'param': param,
                'summary_path': sp,
                'done': sp.exists() and not args.force,
                'tag': f"{corruption}/{run_subdir(corruption, param)}",
            })

    n_total = len(jobs)
    n_pending = sum(1 for j in jobs if not j['done'])
    n_done = n_total - n_pending

    print(f"seq:        {seq_tag}")
    print(f"frontend:   {args.frontend}")
    print(f"jobs:       {n_total} total  /  {n_done} already done  /  "
          f"{n_pending} to run")

    if args.dry_run or n_pending == 0:
        for j in jobs:
            tag = "DONE " if j['done'] else "RUN  "
            print(f"  {tag} {j['tag']}")
        return 0

    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = (Path(args.logs_dir)
                / f"sweep_{args.frontend}_{seq_tag}_{timestamp}.jsonl")
    print(f"progress log: {log_path}")

    t0_all = time.perf_counter()
    n_run = 0
    n_fail = 0

    for j in jobs:
        if j['done']:
            continue
        cmd = [
            sys.executable, args.pipeline,
            "--env", args.env,
            "--difficulty", args.difficulty,
            "--seq", args.seq,
            "--frontend", args.frontend,
            "--results-dir", args.results_dir,
        ]
        if j['corruption'] is not None:
            cmd += ["--corruption", j['corruption'],
                    "--param", f"{j['param']:g}"]
        if args.max_frames is not None:
            cmd += ["--max-frames", str(args.max_frames)]

        n_run += 1
        print(f"\n[{n_run}/{n_pending}] {j['tag']}  ...", flush=True)

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=False)
        dt = time.perf_counter() - t0

        if proc.returncode != 0:
            print(f"  FAILED rc={proc.returncode}  ({dt:.1f}s)")
            n_fail += 1
            with open(log_path, 'a') as f:
                f.write(json.dumps({
                    'tag': j['tag'], 'corruption': j['corruption'],
                    'param': j['param'], 'returncode': proc.returncode,
                    'wall_s': dt, 'status': 'error',
                }) + "\n")
            continue

        # Pull headline numbers from the produced summary.json
        try:
            with open(j['summary_path']) as f:
                summary = json.load(f)
            pl = summary['pipeline']
            ape = summary.get('ape', {}).get('mean')
            rpe_ok = summary.get('rpe_ok', {}).get('mean')
            ent = summary.get('match_entropy', {}).get('mean')
            pt = summary.get('pose_temporal', {})
            lg = summary.get('lightglue_aggregates', {})
            extra = ""
            if ape is not None:
                extra += f"  ape={ape:.4f}"
            if rpe_ok is not None:
                extra += f"  rpe_ok={rpe_ok:.4f}"
            print(f"  ok={pl['ok_frames']}/{pl['ok_frames']+pl['failed_frames']}  "
                  f"fail={pl['failure_rate']:.3f}{extra}")
            if ent is not None:
                print(f"  entropy_mean={ent:.4f}", end='')
            if pt:
                print(f"  R_dev={pt.get('R_dev_mean_deg')}  t_dev={pt.get('t_dev_mean_deg')}", end='')
            if lg:
                print(f"  lg_score={lg.get('score_mean_avg')}  "
                      f"stop_mean={lg.get('stop_mean')}")
            else:
                print()
            print(f"  {dt:.1f}s")
            with open(log_path, 'a') as f:
                f.write(json.dumps({
                    'tag': j['tag'], 'corruption': j['corruption'],
                    'param': j['param'], 'wall_s': dt, 'status': 'ok',
                    'pipeline': pl,
                    'ape_mean': ape, 'rpe_ok_mean': rpe_ok,
                    'entropy_mean': ent,
                    'pose_temporal': pt or None,
                    'lg_aggregates': lg or None,
                }) + "\n")
        except Exception as e:
            print(f"  WARN: could not read summary ({e})")

    dt_all = time.perf_counter() - t0_all
    print(f"\nFinished {n_run} run(s) in {dt_all/60:.1f} min.  {n_fail} failed.")
    print(f"log: {log_path}")


if __name__ == "__main__":
    sys.exit(main() or 0)
