#!/bin/bash
# Run on the computer that hosts Ollama (docs/LLM_SETUP.md). Usage:
#   caffeinate -i bash scripts/llm/run_llm_main.sh [items_per_set] [model ...]
# Brings every model to the same first <items_per_set> items (fixed shuffled order) of each of the four evidence sets in
# "$CONFIG", with prompt v3. Safe to stop and rerun: finished items are skipped.
# A model whose first 3 calls all fail is skipped, so one incompatible model cannot waste the night.
set -uo pipefail
cd "$(dirname "$0")/../.."
CONFIG=${CONFIG:-configs/llm_evidence_v3.txt}  # set CONFIG=configs/llm_evidence_v3_folds1to4.txt for the other folds
T=${1:-60}; shift || true
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(qwen3.5:9b llama3.1:8b qwen2.5:7b gemma4:12b gpt-oss:20b qwen3.6:latest)
LOG="logs/llm_main_$(date +%Y%m%d_%H%M%S).log"; echo "Log: $LOG"
count() { if [ -f "$1" ]; then grep -c . "$1" || true; else echo 0; fi; }  # grep -c prints 0 and fails on an empty file
for MODEL in "${MODELS[@]}"; do
  PROMPT=${PROMPT:-v3}; TAG="$(echo "$MODEL" | tr ':/' '__')_p${PROMPT#v}"
  FIRST=$(grep -v '^#' "$CONFIG" | head -1 | awk '{print $1}'); OUT1="$(dirname "$FIRST")/llm/$TAG.jsonl"
  if [ "$(count "$OUT1")" -lt 3 ]; then   # smoke test: 3 items on the first set
    python scripts/llm/llm_generate_claims.py --evidence "$FIRST" --model "$MODEL" --prompt "$PROMPT" --out "$OUT1" --limit $((3 - $(count "$OUT1"))) < /dev/null 2>&1 | tee -a "$LOG"
    BAD=$(python -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()][:3]; print(sum(x['parsed'] is None for x in r))" "$OUT1")
    if [ "$BAD" -ge 3 ]; then echo "SKIPPING $MODEL: first 3 calls failed (see $OUT1)" | tee -a "$LOG"; continue; fi
  fi
  grep -v '^#' "$CONFIG" | while read -r EV MODELS_DIR PROBES; do
    [ -z "$EV" ] && continue
    OUT="$(dirname "$EV")/llm/$TAG.jsonl"; N=$((T - $(count "$OUT")))
    [ "$N" -le 0 ] && continue
    echo "$(date '+%H:%M') $MODEL: $N items -> $OUT" | tee -a "$LOG"
    python scripts/llm/llm_generate_claims.py --evidence "$EV" --model "$MODEL" --prompt "$PROMPT" --out "$OUT" --limit "$N" < /dev/null 2>&1 | tee -a "$LOG"
  done
done
echo "$(date '+%H:%M') All done." | tee -a "$LOG"
