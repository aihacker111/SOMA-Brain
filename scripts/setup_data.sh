#!/usr/bin/env bash
# Download full Algonauts Project 2027 CNeuroMod dataset (~27.8 GB) via DataLad + git-annex.
# Usage: bash scripts/setup_data.sh /Users/tinvo0908/Desktop/algonauts_2027.competitors
set -euo pipefail

TARGET_DIR="${1:-/Users/tinvo0908/Desktop/algonauts_2027.competitors}"

echo "=== Algonauts Project 2027 DataLad Setup ==="
if ! command -v datalad >/dev/null 2>&1; then
  echo "[ERROR] 'datalad' not found. Install via:"
  echo "  conda install -c conda-forge datalad git-annex"
  exit 1
fi
if ! git annex version >/dev/null 2>&1; then
  echo "[ERROR] 'git-annex' not found. Install via:"
  echo "  brew install git-annex   # macOS"
  echo "  conda install -c conda-forge git-annex   # Linux/H200"
  exit 1
fi

if [ ! -d "$TARGET_DIR/.git" ]; then
  echo "Installing dataset via DataLad into $TARGET_DIR..."
  datalad install -r -s https://github.com/courtois-neuromod/algonauts_2027.competitors.git "$TARGET_DIR"
else
  echo "Repo already exists at $TARGET_DIR — ensuring recursive subdatasets are initialized..."
  (cd "$TARGET_DIR" && datalad get -n -r .)
fi

echo "Fetching full dataset (~27.8 GB) with 8 parallel workers..."
(cd "$TARGET_DIR" && datalad get -r -J8 .)
echo "Done! Verify atlases and fMRI files:"
ls -lh "$TARGET_DIR/atlases/" "$TARGET_DIR/mario/fmri/" "$TARGET_DIR/shinobi/fmri/"
