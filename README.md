# mono-vo-confidence

Confidence-aware failure detection for monocular visual odometry on TartanAir.

Course project for EEE 515 (Machine Vision and Pattern Recognition), ASU, Spring 2026.

## What this is

A monocular VO pipeline built to study whether per-frame confidence signals from the feature matching stage can predict trajectory failure before it happens. The setup compares classical features (SIFT) against learned features (SuperPoint + LightGlue), subjects both to controlled photometric degradation (blur, noise, brightness), and measures whether internal matcher confidence drops *before* pose error spikes.

The research question is failure detection, not switching. Learned features are generally better, so the interesting problem is recognizing when even the good frontend is struggling, not picking between options.

## Status

Week 1 baseline validated. SIFT VO on TartanAir Hospital Easy P000 (563 frames):

| Metric | Value |
|--------|-------|
| APE mean (Sim(3) aligned) | 3.07 m |
| RPE mean (delta=1 frame) | 0.073 m |
| Failure rate | 16% |
| Avg inliers (ok frames) | 210 |
| Avg inlier ratio | 80% |

Pipeline is deterministic (`cv2.setRNGSeed(42)`) and logs per-frame matching stats, APE, and RPE to CSV plus a summary JSON for every run.

Next: Week 2 degradation sweeps (blur/noise/brightness across parameter ranges), then Week 3-4 SuperPoint + LightGlue integration and confidence signal correlation.

## Repo layout

```
config/              YAML configs for dataset paths and run parameters
scripts/             Dataset download and verification utilities
src/                 Pipeline code
data/                TartanAir symlink (gitignored, see setup)
logs/                Run logs (gitignored)
results/             Trajectories, metrics CSVs, summary JSONs (gitignored)
tartanair_tools/     Upstream TartanAir eval code (gitignored, see setup)
```

## Setup

Python environment (conda):

```
conda create -n eee515-final python=3.11
conda activate eee515-final
pip install -r requirements.txt
```

Main dependencies: OpenCV 4.13, PyTorch 2.6+cu124, evo, scipy, numpy. LightGlue and SuperPoint are installed from their respective upstream repos (see `requirements.txt` for pins).

TartanAir dataset:

```
bash scripts/download_tartanair.sh
python scripts/verify_tartanair.py
```

The download script symlinks TartanAir to `data/tartanair/` from wherever it was actually stored. Adjust the target path in the script before running.

Clone TartanAir's evaluation tools separately if needed:

```
git clone https://github.com/castacks/tartanair_tools.git
```

## Usage

Run VO on a sequence:

```
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000
```

Quick test on 50 frames:

```
python src/vo_pipeline.py --env hospital --difficulty Easy --seq P000 --max-frames 50
```

All outputs go to `results/` tagged by sequence:

- `est_{tag}.tum` and `gt_{tag}.tum` for evo
- `metrics_{tag}.csv` with per-frame inlier count, match count, status, APE, RPE
- `summary_{tag}.json` with run parameters and APE/RPE summary stats

The pipeline also prints summary statistics to stdout at the end of each run.

## Dataset convention notes

TartanAir V1 uses two directory layouts across different downloads: `env/difficulty/seq/` and `env/env/difficulty/seq/`. The pipeline auto-detects which is present.

Intrinsics are fixed across all TartanAir sequences:

```
K = [[320,   0, 320],
     [  0, 320, 240],
     [  0,   0,   1]]
```

Pose files store camera-to-world transforms in NED world coordinates, one line per frame, format: `tx ty tz qx qy qz qw`. Scipy convention is scalar-last, so `Rotation.from_quat([qx, qy, qz, qw])` works directly.

Easy vs Hard refers to camera motion aggressiveness, not image quality. Image degradation in this project comes from synthetic augmentation applied on top of clean sequences.

## References

Core references for the project:

- Bamdad et al., 2025. SELM-SLAM3: SuperPoint + LightGlue frontend for ORB-SLAM3. arXiv:2510.20549
- DeTone et al., 2018. SuperPoint: self-supervised interest point detection and description
- Lindenberger et al., 2023. LightGlue: local feature matching at light speed
- Wang et al., 2020. TartanAir: a dataset to push the limits of visual SLAM
- Campos et al., 2021. ORB-SLAM3

## License

No license specified yet. Course project, code will be released publicly after the semester ends.
