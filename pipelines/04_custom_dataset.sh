#!/bin/bash
# Step 4 (CPU, after step 2): external test on the Custom Collected Dataset with the State Farm models applied unchanged; writes the
# LLM items for step 5. The --budget-s options exist for time-limited sandboxes; scripts resume if interrupted
# (rerun the same line with the same --out folder). Usage: bash pipelines/04_custom_dataset.sh
set -euo pipefail; cd "$(dirname "$0")/.."
ts() { date +%Y%m%d_%H%M%S; }
D=results/$(ts)_custom_recognition_transfer; python scripts/custom_dataset/recognition_transfer.py --out $D; echo $D > logs/custom_recognition_dir.txt
D=results/$(ts)_custom_evidence_and_checks; python scripts/custom_dataset/evidence_and_checks.py --out $D --max-sets 999 --budget-s 1e9; echo $D > logs/custom_checks_dir.txt
D=results/$(ts)_custom_quality_shift; python scripts/custom_dataset/quality_shift.py --checks $(cat logs/custom_checks_dir.txt) --out $D; echo $D > logs/custom_quality_dir.txt
D=results/$(ts)_custom_probes; python scripts/custom_dataset/custom_probes.py --out $D --budget-s 1e9; echo $D > logs/custom_probes_dir.txt
D=results/$(ts)_custom_cause_sets; python scripts/custom_dataset/custom_cause_sets.py --probes $(cat logs/custom_probes_dir.txt) --out $D; echo $D > logs/custom_sets_dir.txt
D=results/$(ts)_custom_planted; python scripts/custom_dataset/custom_planted.py --out $D --budget-s 1e9; echo $D > logs/custom_planted_dir.txt
D=results/$(ts)_custom_llm_items; python scripts/custom_dataset/build_llm_items.py --probes $(cat logs/custom_probes_dir.txt) --out $D; echo $D > logs/custom_llm_items_dir.txt
echo "Custom Collected Dataset pipeline done. Next: LLM runs (pipelines/05_llm_runs_local.sh)."
