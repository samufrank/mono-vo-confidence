# mono-vo-confidence

Confidence-aware failure detection for monocular visual odometry on TartanAir.

## What this is

A monocular VO pipeline built to study whether per-frame confidence signals from the feature matching stage can predict trajectory failure before it happens. The setup compares classical features (SIFT) against learned features (SuperPoint + LightGlue), subjects both to controlled photometric degradation (blur, noise, brightness), and measures whether internal matcher confidence and geometric diagnostics drop *before* pose error spikes.

The research question is failure detection layered on top of a learned-feature VO pipeline, not switching between frontends. Learned features are generally better; the interesting problem is recognizing when even the good frontend is struggling.

## Status

Week 5 complete. Both frontends characterized across three environments under three corruption types. Per-frame signal predictivity analyzed with multiple methodological controls. Detector design specified; implementation pending.

**Clean baselines:**

| Sequence | Frames | SIFT Fail% | SP Fail% | SIFT ATE (m) | SP ATE (m) |
|----------|--------|-----------|----------|--------------|------------|
| Hospital Easy P000 | 562 | 16.2% | 5.0% | 3.07 | 0.79 |
| Neighborhood Easy P000 | 4203 | 17.2% | 5.1% | 19.18 | 10.82 |
| Japanese Alley Easy P001 | 1057 | 20.2% | 2.5% | 4.23 | 3.76 |

**Degradation sweep coverage:** All three sequences × both frontends × three corruption types (Gaussian blur 14 points, Gaussian noise 7 points, brightness 5 points). ~162 sweep runs total.

**Headline finding:** SP+LightGlue degrades more gracefully than SIFT under blur across all environments. At σ=6 blur, SP failure rate stays ≤16% while SIFT failure rate climbs to 45-74%. Under noise both frontends collapse but SP delays the collapse by ~3 severity steps. Under brightness reduction SP barely degrades.

**Per-frame predictivity:** Pose temporal direction-deviation (`pose_t_dev_deg`) with rolling-mean windowing achieves AUC ~0.92 on SP for blur and brightness, ~0.88 for noise. Multi-signal logistic regression is comparable but doesn't substantially beat the single windowed signal under honest evaluation (block CV, leave-one-sequence-out CV). LightGlue's named confidence signals (matchability, early-exit) are near-perfect predictors of insufficient-matches failures specifically, complementing pose temporal consistency for chirality failures.

Pipeline is deterministic (`cv2.setRNGSeed`, `cv2.setNumThreads(1)`, per-frame reseeding, `cudnn.deterministic=True` for SP) and logs per-frame matching stats, LightGlue internal signals, match spatial entropy, pose temporal consistency, APE, RPE, GT translation magnitude, and wall-clock timing.

Next: hysteresis detector implementation and trajectory evaluation.

## Repo layout

```
src/
  vo_pipeline.py                              Pipeline supporting SIFT and SP+LightGlue
                                              with ImageNet-C-aligned corruption module
scripts/
  run_sweep.py                                Unified per-frontend degradation sweep runner
  analyze_sweep.py                            Single-frontend deep dive
  compare_frontends.py                        SIFT vs SP on one sequence
  compare_environments.py                     Cross-environment overlay
  compare_ok_intersection.py                  Frame-level ok-set intersection
  analyze_signal_predictivity.py              Initial per-frame signal AUC + lead time
  analyze_signal_predictivity_extended.py     Five follow-up tests
  analyze_signal_predictivity_gaps.py         Eleven gap-closure tests
  analyze_signal_predictivity_verification.py Causal-windowing + block-CV verification
  probe_lightglue.py                          One-shot SP+LightGlue API probe
  download_tartanair.sh                       Dataset download
  verify_tartanair.py                         Dataset verification
config/
  tartanair_config.yaml                       Dataset paths and run parameters
data/                                          TartanAir symlink (gitignored)
results/                                       Hierarchical output (gitignored, regenerable)
analysis/                                      Sweep + predictivity analysis (gitignored, regenerable)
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

The download script symlinks TartanAir to `data/tartanair/` from wherever it was actually stored. Adjust the target path in the script before running.

## Usage

### Run VO on a TartanAir sequence

```
# SIFT frontend, clean
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000

# SuperPoint + LightGlue frontend, clean
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --frontend superpoint

# With degradation (continuous parameter)
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --frontend superpoint --corruption gaussian_blur --param 2.0

# With ImageNet-C severity level (1-5)
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --corruption gaussian_noise --severity 3
```

Available corruptions: `gaussian_blur`, `gaussian_noise`, `shot_noise`, `brightness`, `contrast`. Parameters follow ImageNet-C conventions (Hendrycks & Dietterich, ICLR 2019), with brightness deviating to model dimming rather than brightening.

### Run on custom video or image directory

```
python src/vo_pipeline.py --input path/to/video.mp4 --tag iphone_clip_a \
    --frontend superpoint --no-gt \
    --fx 1450 --fy 1450 --cx 960 --cy 540
```

### Sweep one (sequence, frontend) across all corruption types

```
python scripts/run_sweep.py --env hospital --difficulty Easy --seq P000 \
    --frontend superpoint --include-clean
```

Resumable: skips runs whose `summary.json` already exists. Use `--force` to re-run anyway.

### Analyze sweeps

```
# Single-frontend deep dive
python scripts/analyze_sweep.py --env hospital --difficulty Easy --seq P000 \
    --corruption gaussian_blur

# Cross-frontend on one sequence
python scripts/compare_frontends.py --seq hospital_Easy_P000

# Cross-environment overlay
python scripts/compare_environments.py

# Per-frame signal predictivity
python scripts/analyze_signal_predictivity.py
python scripts/analyze_signal_predictivity_extended.py
python scripts/analyze_signal_predictivity_gaps.py
python scripts/analyze_signal_predictivity_verification.py
```

## Output structure

Results self-organize into a hierarchy:

```
results/
  hospital_Easy_P000/
    gt.tum                                          Shared ground truth (one per sequence)
    sift/
      clean/                                        est.tum, metrics.csv, summary.json, sample_f*.png
      gaussian_blur/blur2/                          ...
      gaussian_blur/blur6/                          ...
      gaussian_noise/noise0.18/                     ...
      brightness/bright0.4/                         ...
    superpoint/
      clean/                                        ...
      gaussian_blur/blur2/                          ...
      ...
```

Per-frame metrics CSV columns (both frontends):
`frame, kp_prev, kp_curr, matches, inliers, inlier_ratio, status, time_ms, match_entropy_4x4, pose_R_angle_deg, pose_R_dev_deg, pose_t_dev_deg, ape, rpe, gt_translation`

SuperPoint runs add LightGlue internal signals:
`lg_kp0, lg_kp1, lg_n_matches, lg_score_mean, lg_score_median, lg_score_p25, lg_score_p75, lg_score_std, lg_score_min, lg_frac_matched0, lg_frac_matched1, lg_match0_mean, lg_match1_mean, lg_stop, lg_prune0_mean, lg_prune1_mean, lg_infer_ms`

Summary JSON includes: sequence info, intrinsics, pipeline parameters, degradation specification, pipeline stats (ok/failed/rate, inlier stats, keypoint stats), APE, RPE, RPE-ok (successful frames only), RPE-200 (TartanAir convention), match entropy aggregates, pose temporal aggregates. SP runs additionally include LightGlue config and aggregate signal stats.

## Dataset convention notes

TartanAir V1 intrinsics are fixed across all sequences (640×480):

```
K = [[320,   0, 320],
     [  0, 320, 240],
     [  0,   0,   1]]
```

Pose files store camera-to-world transforms in NED world coordinates: `tx ty tz qx qy qz qw`.

Easy vs Hard refers to camera motion aggressiveness, not image quality. Empirically, Easy trajectories produce higher frame-level failure rates in this pipeline due to more near-zero-translation segments that trigger chirality ambiguity in the essential matrix recovery. Image degradation comes from synthetic augmentation applied on top of clean sequences.

## References

- Bamdad et al., 2025. SELM-SLAM3. arXiv:2510.20549
- DeTone et al., 2018. SuperPoint
- Lindenberger et al., 2023. LightGlue
- Wang et al., 2020. TartanAir
- Campos et al., 2021. ORB-SLAM3
- Hendrycks & Dietterich, 2019. ImageNet-C (ICLR 2019)
- Sarlin et al., 2020. SuperGlue
- Liu et al., 2021. MBA-VO
