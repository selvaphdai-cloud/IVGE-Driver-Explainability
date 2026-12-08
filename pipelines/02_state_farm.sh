#!/bin/bash
# Step 2 (CPU): State Farm classifiers, evidence, probes, cause recovery, conformal sets and planted-reliance validation; writes
# the LLM evidence lists configs/llm_evidence_v3.txt and configs/llm_evidence_v3_folds1to4.txt.
# Results go to results/<timestamp>_*; the folder of each step is recorded in logs/*.txt for the next steps.
# Every step is resumable or starts a new timestamped folder; nothing is overwritten. Usage: bash pipelines/02_state_farm.sh
set -euo pipefail; cd "$(dirname "$0")/.."
ts() { date +%Y%m%d_%H%M%S; }
M=results/$(ts)_state_farm_models;  python scripts/state_farm/build_state_farm_models.py --out $M; echo $M > logs/current_models_out.txt
L=results/$(ts)_state_farm_mlp;     python scripts/state_farm/build_state_farm_mlp.py --out $L;    echo $L > logs/current_mlp_models_out.txt
echo "# Evidence files the LLM runs use (fold 0). One per line: <evidence.jsonl> <models dir> [probe dir]" > configs/llm_evidence_v3.txt
for KIND in logreg mlp; do
  MD=$([ $KIND = logreg ] && echo $M || echo $L); T=$(ts)
  EV=results/${T}_evidence_fold0_${KIND}_v3; PR=results/${T}_probes_fold0_${KIND}
  python scripts/state_farm/build_evidence.py --fold 0 --per-class 50 --models $MD --out $EV
  python scripts/state_farm/build_probes.py --fold 0 --per-class 30 --models $MD --out $PR
  python scripts/state_farm/build_probe_evidence.py --fold 0 --probes $PR --models $MD --out-name evidence_v3/probe_evidence.jsonl
  python scripts/state_farm/eval_probe_cause_recovery.py --fold 0 --probes $PR --models $MD --tag cause_recovery_v3groups
  echo "$EV/evidence.jsonl $MD" >> configs/llm_evidence_v3.txt
  echo "$PR/evidence_v3/probe_evidence.jsonl $MD $PR" >> configs/llm_evidence_v3.txt
  echo $EV > logs/current_evidence_${KIND}_v3.txt
  [ $KIND = logreg ] && echo $PR > logs/current_probes_out.txt || echo $PR > logs/current_probes_mlp.txt
done
for EV in $(grep -v '^#' configs/llm_evidence_v3.txt | awk '{print $1}'); do python scripts/llm/template_claims.py --evidence $EV --out $(dirname $EV)/llm/template_top3.jsonl; done
CONFIG=configs/llm_evidence_v3.txt bash scripts/state_farm/score_llm_runs.sh template_top3
bash scripts/state_farm/build_fold_sets.sh          # folds 1-4: evidence (20 per class), probes, cause recovery, template scores
echo "# Folds 1-4. One per line: <evidence.jsonl> <models dir> [probe dir]" > configs/llm_evidence_v3_folds1to4.txt
while IFS=$'\t' read -r F K EV PR MD; do echo "$EV/evidence.jsonl $MD" >> configs/llm_evidence_v3_folds1to4.txt; echo "$PR/evidence_v3/probe_evidence.jsonl $MD $PR" >> configs/llm_evidence_v3_folds1to4.txt; done < logs/fold_sets.tsv
C=results/$(ts)_conformal_cause_sets
python scripts/state_farm/conformal_cause_sets.py --stage scores --out $C; python scripts/state_farm/conformal_cause_sets.py --stage sets --out $C
echo $C > logs/current_conformal.txt; python scripts/state_farm/top1_by_score.py
for KIND in logreg mlp; do
  PL=results/$(ts)_planted_validation_${KIND}_v3
  for STAGE in fit eval summarize; do python scripts/state_farm/validate_verifier_planted.py --out $PL --stage $STAGE --kind $KIND --n-test 600 --eval-tag eval_${KIND}_v3; done
  [ $KIND = logreg ] && echo $PL > logs/current_planted_logreg_v3.txt || echo $PL > logs/current_planted_mlp.txt
done
echo "State Farm pipeline done. Next: LLM runs on the machine with Ollama (pipelines/05_llm_runs_local.sh) after steps 3 and 4."
