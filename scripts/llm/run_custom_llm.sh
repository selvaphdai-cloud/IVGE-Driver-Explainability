#!/bin/bash
# LLM explanations of the Custom Collected Dataset items (pipelines/04_custom_dataset.sh writes them): qwen3.6 and gemma4:12b,
# prompt v4 (240 items per model). Resumable.
set -e
cd "$(dirname "$0")/../.."
D=$(cat logs/custom_llm_items_dir.txt)
for m in qwen3.6 gemma4:12b; do
  for s in $D/*_fold?; do
    echo "== $m $(basename $s)"
    python scripts/llm/llm_generate_claims.py --evidence $s/evidence.jsonl --model $m --prompt v4 --out $s/llm/${m//:/_}_v4.jsonl
  done
done
echo "ALL DONE" | tee $D/LLM_RUN_DONE.txt
