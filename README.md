# mono-vo-confidence

Confidence-aware failure detection for monocular visual odometry with learned features (SuperPoint + LightGlue).

## What this is

A monocular VO pipeline instrumented to study whether per-frame confidence signals from the feature matching stage can predict trajectory failure, and whether adaptive responses can improve trajectory accuracy when failure is detected. The system compares classical features (SIFT) against learned features (SuperPoint + LightGlue), subjects both to controlled photometric degradation (blur, noise, brightness), and evaluates a hysteresis-based failure detector with translation attenuation response.

The research question is failure detection and response layered on top of a learned-feature VO pipeline, not switching between frontends.

## Key results

**Primary result:** Translation attenuation (α=0.5) during detected failure improved ATE in 125 of 156 degraded TartanAir runs (80%), with a mean reduction of −0.27 m. In the low-failure-rate regime (0–5%), 95 of 97 runs improved (97.9%).

**LightGlue signal contribution:** Adding LightGlue matchability signals improved detection recall by +9.9 percentage points on noise-corrupted sequences (+29.7 pp at extreme noise), with no precision loss. Blur and brightness failures are purely geometric — LightGlue signals are correctly inactive.

**Zero-cost monitoring:** The detector improved all six clean baselines (up to −1.52 m on Neighborhood Hard), confirming no monitoring-vs-accuracy tradeoff.

**Generalization:** The detector architecture is specific to SuperPoint's clustered chirality failure pattern. Applying it to SIFT improved only 24 of 78 runs.

## Repo layout

```
src/
  vo_pipeline.py                              VO pipeline supporting SIFT and SP+LightGlue
                                              with ImageNet-C-aligned corruption module
  apply_detector.py                           Post-processing failure detector + response strategies
                                              (the main contribution)
scripts/
  run_sweep.py                                Per-frontend degradation sweep runner
  analyze_sweep.py                            Single-frontend deep dive
  analyze_detector_sweep.py                   Detector sweep comparison and breakdown
  compare_detection_quality.py                Approach 1 vs 2 detection quality (LG contribution)
  compare_frontends.py                        SIFT vs SP on one sequence
  compare_environments.py                     Cross-environment overlay
  compare_ok_intersection.py                  Frame-level ok-set intersection
  generate_qualitative_figures.py             Professor-requested qualitative figures
  analyze_signal_predictivity.py              Per-frame signal AUC + lead time
  analyze_signal_predictivity_extended.py     Five follow-up tests
  analyze_signal_predictivity_gaps.py         Eleven gap-closure tests
  analyze_signal_predictivity_verification.py Causal-windowing + block-CV verification
  probe_lightglue.py                          One-shot SP+LightGlue API probe
  download_tartanair.sh                       Dataset download
  verify_tartanair.py                         Dataset verification
config/
  tartanair_config.yaml                       Dataset paths and run parameters
  detector_thresholds_superpoint.json         Calibrated SP detector thresholds (6-env pool)
  detector_thresholds_sift.json               Calibrated SIFT detector thresholds
data/                                          TartanAir symlink + iPhone footage (gitignored)
results/                                       Hierarchical output (gitignored, regenerable)
analysis/                                      Sweep + detector analysis (gitignored, regenerable)
logs/                                          Sweep run logs (gitignored)
tartanair_tools/                               Upstream TartanAir eval code (gitignored)
```

## Setup

Python environment:

```
pip install -r requirements.txt
```

Main dependencies: OpenCV 4.13, PyTorch 2.6+cu124, evo, scipy, numpy, matplotlib, scikit-learn, pandas. LightGlue and SuperPoint installed from upstream repos (see `requirements.txt`).

TartanAir dataset:

```
bash scripts/download_tartanair.sh
python scripts/verify_tartanair.py
```

## Usage

### Run VO pipeline

```bash
# SuperPoint + LightGlue on TartanAir
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 --frontend superpoint

# With degradation
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --frontend superpoint --corruption gaussian_blur --param 2.0

# On custom video/images
python src/vo_pipeline.py --input path/to/video.mp4 --tag my_sequence \
    --frontend superpoint --no-gt --fx 1325 --fy 1325 --cx 960 --cy 540
```

### Run degradation sweep

```bash
python scripts/run_sweep.py --env hospital --difficulty Easy --seq P000 \
    --frontend superpoint --include-clean
```

### Apply failure detector

```bash
# Calibrate thresholds from clean baselines
python src/apply_detector.py --part calibrate --frontend superpoint

# Single-run detection + trajectory recomputation
python src/apply_detector.py --part detect --frontend superpoint \
    --env hospital_Easy_P000 --corruption gaussian_blur --param blur3 \
    --lg_stop_thresh 0 --A_lgfm 0.15 --B_lgfm 0.30 --thresh_matches 20 --M_exit 3 \
    --response attenuate --alpha 0.5

# Full sweep across all environments and corruptions
python src/apply_detector.py --part sweep --frontend superpoint \
    --lg_stop_thresh 0 --A_lgfm 0.15 --B_lgfm 0.30 --thresh_matches 20 --M_exit 3 \
    --response attenuate --alpha 0.5
```

Available response strategies: `hold`, `selective`, `attenuate`, `interpolate`, `constvel`, `median`, `adaptive`, `trigger_specific`.

### Analyze results

```bash
# Compare all detector sweeps
python scripts/analyze_detector_sweep.py --compare

# LightGlue contribution analysis (Approach 1 vs 2)
python scripts/compare_detection_quality.py \
    --ap1 analysis/detector_sweep_superpoint_approach1_attenuate_a0.5/sweep_summary.csv \
    --ap2 analysis/detector_sweep_superpoint_approach2_attenuate_a0.5/sweep_summary.csv

# Generate qualitative figures
python scripts/generate_qualitative_figures.py \
    --frames-dir data/iphone/seq3_skip3 \
    --metrics results/iphone_seq3_skip3/superpoint/clean/detector_metrics.csv
```

## Output structure

```
results/
  hospital_Easy_P000/
    gt.tum                                   Ground truth (one per sequence)
    superpoint/
      clean/                                 est.tum, metrics.csv, summary.json
        detector_metrics.csv                 Metrics + detector state columns
        est_detector.tum                     Recomputed trajectory
      gaussian_blur/blur2/                   ...
      gaussian_noise/noise0.18/              ...
analysis/
  detector_sweep_superpoint_approach1_attenuate_a0.5/
    sweep_summary.csv                        156-run primary result
  lg_contribution/
    recall_by_severity.png                   LG detection quality figure
    ap1_vs_ap2_merged.csv                    Merged comparison data
  qualitative_figures/
    confidence_comparison.png                NORMAL vs DEGRADED frame comparison
    signal_trace.png                         Signal trace with detector state
    pipeline_intermediates.png               Raw → keypoints → matches
```

## Dataset notes

TartanAir V1 intrinsics (640×480): `fx=fy=320, cx=320, cy=240`. Poses are NED: `tx ty tz qx qy qz qw`.

Easy vs Hard refers to camera motion aggressiveness, not image quality. Empirically, Easy trajectories have higher clean failure rates due to more near-zero-translation segments.

## References

- Bamdad et al., 2025. SELM-SLAM3
- DeTone et al., 2018. SuperPoint
- Lindenberger et al., 2023. LightGlue
- Wang et al., 2020. TartanAir
- Campos et al., 2021. ORB-SLAM3
- Hendrycks & Dietterich, 2019. ImageNet-C
