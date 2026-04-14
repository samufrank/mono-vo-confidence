#!/bin/bash
# ==============================================================================
# TartanAir V1 Download Script
# ==============================================================================
# Downloads image_left and depth_left for ALL environments, Easy + Hard.
# Poses (pose_left.txt) are included automatically with any modality download.
#
# Total size: ~140 GB (left RGB + left depth, all environments)
# Full dataset with all modalities/cameras would be ~3 TB -- we skip that.
#
# What we download:
#   - image_left (RGB PNGs)     -- primary input for monocular VO
#   - depth_left (numpy arrays) -- for analysis (depth vs feature failure)
#   - pose_left.txt             -- ground truth (included automatically)
#
# What we skip:
#   - image_right, depth_right  -- not needed for monocular pipeline
#   - segmentation              -- not used
#   - optical flow              -- not used
#
# If the AirLab server is slow, add --huggingface to the download commands.
#
# Usage:
#   chmod +x download_tartanair.sh
#   ./download_tartanair.sh /path/to/data/tartanair
# ==============================================================================

set -euo pipefail

# --- Configuration ---
TARTANAIR_TOOLS_REPO="https://github.com/castacks/tartanair_tools.git"
TOOLS_DIR="./tartanair_tools"

# --- Parse args ---
if [ $# -lt 1 ]; then
    echo "Usage: $0 <output_directory>"
    echo "  e.g. $0 data/tartanair"
    exit 1
fi

mkdir -p "$1"
OUTPUT_DIR="$(cd "$1" && pwd)"

# --- Clone tools if needed ---
if [ ! -d "$TOOLS_DIR" ]; then
    echo ">>> Cloning tartanair_tools..."
    git clone "$TARTANAIR_TOOLS_REPO" "$TOOLS_DIR"
fi

# --- Install dependencies ---
echo ">>> Installing download dependencies..."
pip install boto3 colorama minio --quiet

echo ""
echo "============================================================"
echo "  TartanAir V1 Download — All Environments"
echo "============================================================"
echo "  Output:      $OUTPUT_DIR"
echo "  Modalities:  image_left, depth_left, pose_left"
echo "  Difficulty:  Easy + Hard"
echo "  Est. size:   ~140 GB"
echo "============================================================"
echo ""

cd "$TOOLS_DIR"

echo ">>> [1/2] Downloading RGB left images (all environments)..."
echo ""
python download_training.py \
    --output-dir "$OUTPUT_DIR" \
    --rgb --only-left --unzip --huggingface

echo ""
echo ">>> [2/2] Downloading depth left (all environments)..."
echo ""
python download_training.py \
    --output-dir "$OUTPUT_DIR" \
    --depth --only-left --unzip --huggingface

cd -

# --- Quick verification ---
echo ""
echo ">>> Download complete. Checking what we got..."
echo ""

env_count=0
for env_dir in "$OUTPUT_DIR"/*/; do
    [ ! -d "$env_dir" ] && continue
    env_name=$(basename "$env_dir")
    env_count=$((env_count + 1))

    for diff in Easy Hard; do
        diff_dir="$env_dir/$diff"
        [ ! -d "$diff_dir" ] && continue
        traj_count=$(find "$diff_dir" -maxdepth 1 -type d -name "P*" | wc -l)
        echo "  $env_name/$diff: $traj_count trajectories"
    done
done

echo ""
echo "  Total environments: $env_count"
echo "  Total disk usage:"
du -sh "$OUTPUT_DIR"
echo ""
echo ">>> Next: run verify_tartanair.py for detailed checks"
echo "    python verify_tartanair.py $OUTPUT_DIR"
