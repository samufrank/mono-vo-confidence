# mono-vo-confidence

Confidence-aware failure detection for monocular visual odometry on TartanAir.

## What this is

A monocular VO pipeline built to study whether per-frame confidence signals from the feature matching stage can predict trajectory failure before it happens. The setup compares classical features (SIFT) against learned features (SuperPoint + LightGlue), subjects both to controlled photometric degradation (blur, noise, brightness), and measures whether internal matcher confidence drops *before* pose error spikes.

The research question is failure detection, not switching. Learned features are generally better, so the interesting problem is recognizing when even the good frontend is struggling, not picking between options.

## Status

Week 2 complete. SIFT baseline validated and characterized under degradation across 3 environments.

**Clean baselines (SIFT, nfeatures=2000):**

| Sequence | Frames | Fail% | kp mean | Inliers | RPE-ok (m) | ATE (m) |
|----------|--------|-------|---------|---------|------------|---------|
| Hospital Easy P000 | 562 | 16.2% | 592 | 210 | 0.083 | 3.07 |
| Hospital Hard P037 | 403 | 3.7% | 640 | 190 | 0.206 | 1.72 |
| Neighborhood Easy P000 | 4203 | 17.2% | 1944 | 611 | 0.217 | 19.2 |
| Neighborhood Hard P000 | 2316 | 10.7% | 1956 | 536 | 0.365 | 19.5 |
| Japanese Alley Easy P001 | 1057 | 20.2% | 648 | 241 | 0.265 | 4.24 |
| Japanese Alley Hard P000 | 397 | 5.6% | 839 | 313 | 0.442 | 3.60 |

**Degradation sweeps completed:**
- Hospital Easy P000: Gaussian blur (14 severity points), Gaussian noise (7 points), brightness (5 points)
- Neighborhood Easy P000: blur + noise (3 points each)
- Japanese Alley Easy P001: blur + noise (3 points each) + brightness (5 points)

Pipeline is deterministic (`cv2.setRNGSeed`, `cv2.setNumThreads(1)`, per-frame reseeding) and logs per-frame matching stats, APE, RPE, GT translation magnitude, and wall-clock timing.

Next: SuperPoint + LightGlue integration and confidence signal evaluation.

## Repo layout

```
src/
  vo_pipeline.py           Pipeline with SIFT frontend + ImageNet-C corruption module
scripts/
  analyze_sweep.py         Batch sweep analysis: summary CSV, plots, failure-split, report
  organize_results.py      (legacy) File reorganizer, no longer needed
  download_tartanair.sh    Dataset download
  verify_tartanair.py      Dataset verification
config/
  tartanair_config.yaml    Dataset paths and run parameters
data/                      TartanAir symlink (gitignored)
results/                   Hierarchical output (gitignored, regenerable)
analysis/                  Sweep analysis output (gitignored, regenerable)
logs/                      Console logs (gitignored)
tartanair_tools/           Upstream TartanAir eval code (gitignored)
```

## Setup

Python environment:

```
pip install -r requirements.txt
```

Main dependencies: OpenCV 4.13, PyTorch 2.6+cu124, evo, scipy, numpy, matplotlib. LightGlue and SuperPoint installed from upstream repos (see `requirements.txt`).

TartanAir dataset:

```
bash scripts/download_tartanair.sh
python scripts/verify_tartanair.py
```

The download script symlinks TartanAir to `data/tartanair/` from wherever it was actually stored. Adjust the target path in the script before running.

## Usage

Run VO on a sequence (clean):

```
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000
```

Run with degradation:

```
# Continuous parameter
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --corruption gaussian_blur --param 2.0

# ImageNet-C severity level (1-5)
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 \
    --corruption gaussian_noise --severity 3
```

Available corruptions: `gaussian_blur`, `gaussian_noise`, `shot_noise`, `brightness`, `contrast`. Parameters follow ImageNet-C conventions (Hendrycks & Dietterich, ICLR 2019).

Analyze a sweep:

```
python scripts/analyze_sweep.py --env hospital --difficulty Easy --seq P000 \
    --corruption gaussian_blur
```

Produces `analysis/{corruption}_{seq_tag}/` with summary CSV, 10 plots, failure-split analysis, and auto-flagged observations.

## Output structure

Results self-organize into a hierarchy:

```
results/
  hospital_Easy_P000/
    gt.tum                                  Shared ground truth (one per sequence)
    clean/
      est.tum, metrics.csv, summary.json, sample_f0100.png
    gaussian_blur/
      blur2/
        est.tum, metrics.csv, summary.json, sample_f0100.png
      blur3/
        ...
```

Per-frame metrics CSV columns: frame, kp_prev, kp_curr, matches, inliers, inlier_ratio, status, time_ms, ape, rpe, gt_translation.

Summary JSON includes: sequence info, pipeline parameters, degradation specification, pipeline stats (ok/failed/rate, inlier stats, keypoint stats), APE, RPE, RPE-ok (successful frames only), RPE-200 (TartanAir convention).

## Dataset convention notes

TartanAir V1 intrinsics are fixed across all sequences:

```
K = [[320,   0, 320],
     [  0, 320, 240],
     [  0,   0,   1]]
```

Pose files store camera-to-world transforms in NED world coordinates: `tx ty tz qx qy qz qw`.

Easy vs Hard refers to camera motion aggressiveness, not image quality. Empirically, Easy trajectories produce higher frame-level failure rates in this pipeline due to more near-zero-translation segments that trigger chirality ambiguity. Image degradation comes from synthetic augmentation applied on top of clean sequences.

## References

- Bamdad et al., 2025. SELM-SLAM3. arXiv:2510.20549
- DeTone et al., 2018. SuperPoint
- Lindenberger et al., 2023. LightGlue
- Wang et al., 2020. TartanAir
- Campos et al., 2021. ORB-SLAM3
- Hendrycks & Dietterich, 2019. ImageNet-C (ICLR 2019)
- Sarlin et al., 2020. SuperGlue
- Liu et al., 2021. MBA-VO
