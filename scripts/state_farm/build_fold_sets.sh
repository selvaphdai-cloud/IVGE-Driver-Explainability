#!/bin/bash
# Evidence, probes, probe evidence, cause recovery and template scores for folds 1-4 and both classifiers (CPU).
# Resumable: each finished (fold, classifier) is recorded in logs/fold_sets.tsv and skipped on rerun.
# Usage: bash scripts/state_farm/build_fold_sets.sh [max_pairs_this_call]
set -euo pipefail
cd "$(dirname "$0")/../.."
MAX=${1:-99}; done_n=0; TSV=logs/fold_sets.tsv; touch $TSV
LR=$(cat logs/current_models_out.txt); MLP=$(cat logs/current_mlp_models_out.txt)
for FOLD in 1 2 3 4; do for KIND in logreg mlp; do
  grep -q "^$FOLD	$KIND	" $TSV && continue
  [ $done_n -ge $MAX ] && exit 0
  M=$([ $KIND = logreg ] && echo $LR || echo $MLP); TS=$(date +%Y%m%d_%H%M%S)
  E=results/${TS}_evidence_fold${FOLD}_${KIND}_v3; P=results/${TS}_probes_fold${FOLD}_${KIND}
  python3 scripts/state_farm/build_evidence.py --fold $FOLD --per-class 20 --models $M --out $E > /dev/null
  python3 scripts/state_farm/build_probes.py --fold $FOLD --per-class 30 --models $M --out $P > /dev/null
  python3 scripts/state_farm/build_probe_evidence.py --fold $FOLD --probes $P --models $M --out-name evidence_v3/probe_evidence.jsonl > /dev/null
  python3 scripts/state_farm/eval_probe_cause_recovery.py --fold $FOLD --probes $P --models $M --tag cause_recovery_v3groups > /dev/null
  for EV in $E/evidence.jsonl $P/evidence_v3/probe_evidence.jsonl; do
    D=$(dirname $EV); python3 scripts/llm/template_claims.py --evidence $EV --out $D/llm/template_top3.jsonl
    PR=""; [[ $EV == *probe_evidence* ]] && PR="--probes $P"
    python3 scripts/state_farm/verify_llm_claims.py --fold $FOLD --evidence $EV --llm $D/llm/template_top3.jsonl --models $M $PR --out $D/llm/template_top3_verified_$TS > /dev/null
  done
  printf "%s\t%s\t%s\t%s\t%s\n" $FOLD $KIND $E $P $M >> $TSV; echo "fold $FOLD $KIND done"; done_n=$((done_n+1))
done; done
