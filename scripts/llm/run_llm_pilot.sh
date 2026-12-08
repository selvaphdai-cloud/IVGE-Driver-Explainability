#!/bin/bash
# Run on the computer that hosts Ollama. Usage: bash scripts/llm/run_llm_pilot.sh [model] [n] [prompt]
# For each evidence file in configs/llm_evidence_v3.txt (real images and probes, logistic and MLP classifiers),
# writes LLM claims for the next n items, in a fixed shuffled order. Rerunning continues where it stopped.
# Output: <evidence dir>/llm/<model>_p<prompt version>.jsonl  (the 28 Nov prompt-v1 pilot is <model>.jsonl)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:-qwen3.5:9b}; N=${2:-10}; PROMPT=${3:-v3}
TAG="$(echo "$MODEL" | tr ':/' '__')_p${PROMPT#v}"
grep -v '^#' configs/llm_evidence_v3.txt | while read -r EV MODELS PROBES; do
  [ -z "$EV" ] && continue
  python scripts/llm/llm_generate_claims.py --evidence "$EV" --model "$MODEL" --prompt "$PROMPT" --out "$(dirname "$EV")/llm/$TAG.jsonl" --limit "$N" < /dev/null
done
echo "Done with $MODEL (prompt $PROMPT, files named $TAG.jsonl)"
