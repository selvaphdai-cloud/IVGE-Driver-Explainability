#!/bin/bash
# Step 5 (on a computer with Ollama; see docs/LLM_SETUP.md): LLM explanations for all evidence lists written by steps 2-4.
# Every call is resumable: rerun the same command after an interruption. Median generation time on the paper's laptop (Apple M3 Pro,
# 36 GB) was about 15 s (qwen3.6) and 20 s (gemma4:12b) per item, so 1,200 items take about 5-7 hours per model. Usage: bash pipelines/05_llm_runs_local.sh [sf|sf_v4|dna|custom|all]
set -uo pipefail; cd "$(dirname "$0")/.."
WHAT=${1:-all}
if [ "$WHAT" = sf ] || [ "$WHAT" = all ]; then
  CONFIG=configs/llm_evidence_v3.txt PROMPT=v3 bash scripts/llm/run_llm_main.sh 60 qwen3.6:latest gemma4:12b qwen3.5:9b gpt-oss:20b llama3.1:8b qwen2.5:7b
  CONFIG=configs/llm_evidence_v3_folds1to4.txt PROMPT=v3 bash scripts/llm/run_llm_main.sh 60 qwen3.6:latest gemma4:12b
fi
if [ "$WHAT" = sf_v4 ] || [ "$WHAT" = all ]; then
  # contrastive evidence v4 for exactly the items qwen3.6 explained with v3, then qwen3.6 with prompt v4
  echo "# Evidence v4 (runner-up reference), same items as the qwen3.6 v3 runs. <evidence> <models> [probe dir]" > configs/llm_evidence_v4.txt
  grep -hv '^#' configs/llm_evidence_v3.txt configs/llm_evidence_v3_folds1to4.txt | while read -r EV MD PR; do
    [ -z "$EV" ] && continue; D=$(dirname "$EV")
    python scripts/state_farm/build_evidence_v4.py --evidence "$EV" --models "$MD" ${PR:+--probes "$PR"} --only-keys-from "$D/llm/qwen3.6_latest_p3.jsonl"
    V4=$( [ "$(basename "$D")" = evidence_v3 ] && echo "$(dirname "$D")/evidence_v4/$(basename "$EV")" || echo "$D/evidence_v4/$(basename "$EV")" )
    echo "$V4 $MD $PR" >> configs/llm_evidence_v4.txt
    python scripts/llm/template_claims.py --evidence "$V4" --out "$(dirname "$V4")/llm/template_top3.jsonl"
  done
  CONFIG=configs/llm_evidence_v4.txt PROMPT=v4 bash scripts/llm/run_llm_main.sh 60 qwen3.6:latest
fi
if [ "$WHAT" = dna ] || [ "$WHAT" = all ]; then
  CONFIG=configs/llm_evidence_dna.txt PROMPT=d1 bash scripts/llm/run_llm_main.sh 100 qwen3.6:latest gemma4:12b
  CONFIG=configs/llm_evidence_dna.txt PROMPT=d0 bash scripts/llm/run_llm_main.sh 100 qwen3.6:latest
fi
if [ "$WHAT" = custom ] || [ "$WHAT" = all ]; then bash scripts/llm/run_custom_llm.sh; fi
