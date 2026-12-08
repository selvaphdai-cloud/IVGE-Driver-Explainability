#!/usr/bin/env python3
"""Run on the computer that hosts Ollama. Checks Python packages, Apple GPU (MPS) for PyTorch,
and that Ollama is running with the models IVGE needs. Writes logs/mac_env_<timestamp>.json."""
from __future__ import annotations
import argparse
import importlib, json, platform, urllib.request
from datetime import datetime
from pathlib import Path

NEEDED_MODELS = ["qwen3.6:35b", "gpt-oss:20b", "qwen3.5:9b", "gemma4:12b", "llama3.1:8b", "qwen2.5:7b", "qwen3-embedding:0.6b"]
ROOT = Path(__file__).resolve().parents[2]

def version(name: str) -> str:
    try:
        return getattr(importlib.import_module(name), "__version__", "installed")
    except Exception as exc:  # noqa: BLE001
        return f"missing ({type(exc).__name__})"

def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # --help only
    report = {"time": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(), "machine": platform.machine(),
              "packages": {n: version(n) for n in ["numpy", "pandas", "sklearn", "scipy", "torch", "ollama", "pydantic"]}}
    try:
        import torch
        report["torch_mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        report["torch_mps_available"] = False
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as r:
            tags = {m["name"] for m in json.load(r).get("models", [])}
        report["ollama_running"] = True
        aliases = {"qwen3.6:35b": {"qwen3.6:35b", "qwen3.6:latest"}}  # the library lists latest as the 35B tag
        report["models_present"] = {m: bool(aliases.get(m, {m}) & tags) for m in NEEDED_MODELS}
        report["ollama_models_installed"] = sorted(tags)
    except Exception as exc:  # noqa: BLE001
        report["ollama_running"] = False; report["ollama_error"] = str(exc)
    out = ROOT / "logs" / f"mac_env_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)); print(f"\nSaved to {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
