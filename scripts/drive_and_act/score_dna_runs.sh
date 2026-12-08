#!/bin/bash
# Score Drive&Act LLM/template outputs for every evidence file in configs/llm_evidence_dna.txt. Usage: bash scripts/drive_and_act/score_dna_runs.sh tag [tag ...]
set -euo pipefail
cd "$(dirname "$0")/../.."; TS=$(date +%Y%m%d_%H%M%S)
grep -v '^#' configs/llm_evidence_dna.txt | while read -r EV MODELS PROBES; do
  [ -z "$EV" ] && continue; D=$(dirname "$EV")
  for T in "$@"; do [ -f "$D/llm/$T.jsonl" ] || continue
    python3 scripts/drive_and_act/verify_dna_claims.py --evidence "$EV" --llm "$D/llm/$T.jsonl" --out "$D/llm/${T}_verified_$TS" > /dev/null < /dev/null; echo "$D/llm/${T}_verified_$TS"; done
done
