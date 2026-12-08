#!/bin/bash
# Step 1 (CPU, needs requirements-extract.txt): MediaPipe keypoints for State Farm and the Custom Collected Dataset, and the
# driver-disjoint State Farm folds. Download the three MediaPipe task models into models/ first (see README).
# Usage: bash pipelines/01_extract_keypoints.sh [state_farm|custom|all]
set -euo pipefail; cd "$(dirname "$0")/.."
WHAT=${1:-all}; P() { python scripts/path_of.py "$1"; }
MODELS="--face-model models/face_landmarker.task --pose-model models/pose_landmarker.task --hand-model models/hand_landmarker.task"
if [ "$WHAT" != custom ]; then
  python scripts/state_farm/extract_keypoints.py --dataset state_farm --dataset-root "$(P state_farm_images)" --output "$(P state_farm_features)" $MODELS
  python scripts/state_farm/make_folds.py
fi
if [ "$WHAT" != state_farm ]; then
  python scripts/state_farm/extract_keypoints.py --dataset custom --dataset-root "$(P custom_images)" --output "$(P custom_features)" $MODELS
fi
