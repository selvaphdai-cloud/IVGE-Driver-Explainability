#!/bin/bash
# Step 3 (CPU): Drive&Act clips, classifiers, probes, evidence, conformal sets, template baseline and Kinect frames for the figures;
# writes configs/llm_evidence_dna.txt. Usage: bash pipelines/03_drive_and_act.sh
set -euo pipefail; cd "$(dirname "$0")/.."
ts() { date +%Y%m%d_%H%M%S; }
python scripts/drive_and_act/prepare_drive_and_act.py                         # writes logs/current_dna_prepared.txt
DM=results/$(ts)_dna_models; python scripts/drive_and_act/build_dna_models.py --out $DM; echo $DM > logs/current_dna_models.txt
PROBES=""
for S in 0 1 2; do for K in logreg mlp; do P=results/$(ts)_dna_probes_split${S}_${K}; python scripts/drive_and_act/build_dna_probes.py --split $S --kind $K --out $P; PROBES="$PROBES $P"; done; done
echo $PROBES > logs/current_dna_probes.txt
echo "# Drive&Act evidence (prompt d1). <evidence.jsonl> <models dir> [probe dir]" > configs/llm_evidence_dna.txt
for S in 0 1 2; do for K in logreg mlp; do
  python scripts/drive_and_act/build_dna_evidence.py --split $S --kind $K
  EV=$(ls -d results/*_dna_evidence_split${S}_${K} | tail -1); P=$(tr ' ' '\n' < logs/current_dna_probes.txt | grep "split${S}_${K}$")
  echo "$EV/evidence.jsonl $DM" >> configs/llm_evidence_dna.txt; echo "$EV/probes/probe_evidence.jsonl $DM $P" >> configs/llm_evidence_dna.txt
done; done
C=results/$(ts)_dna_cause_sets
python scripts/drive_and_act/dna_cause_sets.py --stage scores --out $C   # resumable: finished probe sets are skipped
python scripts/drive_and_act/dna_cause_sets.py --stage sets --out $C; echo $C > logs/current_dna_cause_sets.txt
for EV in $(grep -v '^#' configs/llm_evidence_dna.txt | awk '{print $1}'); do python scripts/llm/template_claims.py --evidence $EV --out $(dirname $EV)/llm/template_top3.jsonl; done
bash scripts/drive_and_act/score_dna_runs.sh template_top3
python scripts/drive_and_act/extract_kinect_frames.py --samples 6152 2782 1624 7537 7329 1334   # illustration only (Figs 8 and 10)
echo "Drive&Act pipeline done. Next: LLM runs (pipelines/05_llm_runs_local.sh)."
