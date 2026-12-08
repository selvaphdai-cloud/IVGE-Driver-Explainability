#!/bin/bash
# Step 6 (CPU, after step 5): verify every LLM claim (narration and model checks) and pool the results into the paper's tables.
# Tags are listed in the order used for the paper: the bootstrap draws depend on it (six-model table: CIs may differ in the last digit).
# Usage: bash pipelines/06_score_and_summarize.sh
set -euo pipefail; cd "$(dirname "$0")/.."
ts() { date +%Y%m%d_%H%M%S; }
# State Farm (Tables 12-13; prompt v3 vs v4 comparison)
for C in configs/llm_evidence_v3.txt configs/llm_evidence_v3_folds1to4.txt; do
  CONFIG=$C bash scripts/state_farm/score_llm_runs.sh qwen3.6_latest_p3 gemma4_12b_p3 qwen3.5_9b_p3 gpt-oss_20b_p3 llama3.1_8b_p3 qwen2.5_7b_p3 template_top3
done
CONFIG=configs/llm_evidence_v4.txt bash scripts/state_farm/score_llm_runs.sh qwen3.6_latest_p4 template_top3
A=results/$(ts)_llm_allfolds_qwen3.6_gemma4; python scripts/state_farm/summarize_state_farm_llm.py --sets configs/llm_evidence_v3.txt configs/llm_evidence_v3_folds1to4.txt \
   --tags qwen3.6_latest_p3 gemma4_12b_p3 template_top3 --restrict qwen3.6_latest_p3 --out $A; echo $A > logs/current_llm_allfolds.txt
S6=results/$(ts)_llm_comparison_fold0_6models; python scripts/state_farm/summarize_state_farm_llm.py --sets configs/llm_evidence_v3.txt \
   --tags qwen3.5_9b_p3 qwen3.6_latest_p3 gemma4_12b_p3 gpt-oss_20b_p3 llama3.1_8b_p3 qwen2.5_7b_p3 template_top3 --restrict qwen3.6_latest_p3 --ci-unit item --out $S6
V4=results/$(ts)_llm_v4; python scripts/state_farm/summarize_state_farm_llm.py --sets configs/llm_evidence_v4.txt --tags qwen3.6_latest_p4 template_top3 --restrict qwen3.6_latest_p4 --out $V4
python scripts/state_farm/compare_runs.py --a $A --tag-a qwen3.6_latest --b $V4 --tag-b qwen3.6_latest
# Drive&Act (Tables 12 and 14; movement check)
bash scripts/drive_and_act/score_dna_runs.sh qwen3.6_latest_pd1 gemma4_12b_pd1 qwen3.6_latest_pd0
D1=results/$(ts)_dna_llm_summary; python scripts/drive_and_act/summarize_dna_llm.py --tags qwen3.6_latest_pd1 gemma4_12b_pd1 template_top3 --out $D1; echo $D1 > logs/current_dna_llm_summary.txt
D0=results/$(ts)_dna_llm_summary_with_d0; python scripts/drive_and_act/summarize_dna_llm.py --tags qwen3.6_latest_pd0 qwen3.6_latest_pd1 template_top3 --out $D0; echo $D0 > logs/current_dna_llm_summary_d0.txt
python scripts/drive_and_act/model_check_by_tag.py
python scripts/drive_and_act/check_claim_movement.py --tags qwen3.6_latest_pd1 gemma4_12b_pd1 qwen3.6_latest_pd0 template_top3
MV=$(ls -d results/*_dna_movement_check | tail -1); python scripts/drive_and_act/summarize_movement_check.py $MV; echo $MV > logs/current_dna_movement_check.txt
python scripts/analysis/masking_ablation.py
# Custom Collected Dataset (Tables 15-16)
D=results/$(ts)_custom_llm_summary; python scripts/custom_dataset/summarize_custom_llm.py --items $(cat logs/custom_llm_items_dir.txt) --sets $(cat logs/custom_sets_dir.txt) \
   --tags template qwen3.6_v4 gemma4_12b_v4 --out $D; echo $D > logs/custom_llm_summary_dir.txt
echo "Summaries done. Next: bash pipelines/07_figures.sh"
