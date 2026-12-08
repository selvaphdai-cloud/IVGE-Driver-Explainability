#!/bin/bash
# Step 7: all paper figures (PDF and 300-dpi PNG) into figures/. Usage: bash pipelines/07_figures.sh
set -euo pipefail; cd "$(dirname "$0")/../scripts/figures"
for f in fig_workflow fig_architecture fig_verification fig_stage1_keypoints fig_kgnar_recognition fig3_validity fig4_llm fig4_inference fig5_keypoints_only fig_amrita_results fig_amrita_inference; do
  echo "== $f"; python $f.py
done
