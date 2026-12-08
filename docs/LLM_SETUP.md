# Running the LLM step (step 5)

The LLMs run locally through [Ollama](https://ollama.com), so no data leave the computer. In the paper they ran on a laptop
(Apple M3 Pro, 36 GB memory); everything else ran on CPU in a Linux virtual machine. Any computer that can run the models
works. The LLM step reads only the evidence files (`evidence.jsonl`) written by steps 2-4: the model never sees an image, the
true label, the driver identity or the known cause of a probe.

## One-time setup

```bash
# 1. Install Ollama from https://ollama.com and start it (desktop app, or `ollama serve`).
# 2. Pull the models used in the paper
ollama pull qwen3.6        # main model (qwen3.6:latest)
ollama pull gemma4:12b     # second model
ollama pull qwen3.5:9b     # the four models below appear only in the six-model comparison (State Farm, fold 0)
ollama pull gpt-oss:20b
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
# 3. Python packages (same environment as the rest of the repository)
pip install -r requirements.txt -r requirements-llm.txt
# 4. Optional check: Python packages and Ollama models present
python scripts/llm/check_mac_env.py
```

## Decoding settings (fixed in `scripts/llm/llm_generate_claims.py`)

Temperature 0, seed 20261128, at most 2,000 output tokens, reasoning switched off, output constrained to the typed claim
schema (gpt-oss cannot switch reasoning off; it runs with low reasoning and a larger token budget). Prompt versions: `v3` (State Farm), `v4` (contrastive evidence; State Farm and the Custom Collected Dataset), `d1`
(Drive&Act) and `d0` (Drive&Act, keypoints only, no model evidence). Use `--dry-run` to print a prompt without calling a model.

## Running

```bash
bash pipelines/05_llm_runs_local.sh all      # or: sf | sf_v4 | dna | custom
```

On macOS, prefix long runs with `caffeinate -i` to keep the computer awake. Every run is resumable: items already written to
the output `.jsonl` are skipped, so rerun the same command after an interruption. If the LLM step runs on a different computer
from steps 2-4, copy the repository folder including `results/`, `logs/` and `configs/llm_evidence_*.txt`, run step 5, and
copy `results/` back before step 6.
