#!/bin/bash
# Score every LLM output file next to the evidence files in "$CONFIG" (CPU; any machine).
# Usage: bash scripts/state_farm/score_llm_runs.sh [tag ...]   e.g. qwen3.5_9b template_top3. Each scoring goes to a new timestamped folder.
set -euo pipefail
cd "$(dirname "$0")/../.."
CONFIG=${CONFIG:-configs/llm_evidence_v3.txt}  # set CONFIG=configs/llm_evidence_v3_folds1to4.txt for the other folds
TS=$(date +%Y%m%d_%H%M%S)
grep -v '^#' "$CONFIG" | while read -r EV MODELS PROBES; do
  [ -z "$EV" ] && continue; D=$(dirname "$EV")
  for T in "$@"; do
    [ -f "$D/llm/$T.jsonl" ] || continue
    python3 scripts/state_farm/verify_llm_claims.py --evidence "$EV" --llm "$D/llm/$T.jsonl" --models "$MODELS" ${PROBES:+--probes "$PROBES"} --out "$D/llm/${T}_verified_$TS" > /dev/null < /dev/null
    echo "$D/llm/${T}_verified_$TS"
  done
done
