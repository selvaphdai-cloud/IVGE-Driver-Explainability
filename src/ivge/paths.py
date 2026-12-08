"""Where the data and earlier outputs are. Dataset locations come from configs/paths.json (relative paths are relative to the
repository root); set the environment variable IVGE_PATHS to use another JSON file. Pipeline steps record the results folder they
wrote in logs/<name>.txt; later steps and the figure scripts find their inputs through these pointer files."""
from __future__ import annotations
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(os.environ.get("IVGE_PATHS", ROOT / "configs" / "paths.json"))

def _resolve(v: str) -> Path:
    p = Path(v).expanduser()
    return p if p.is_absolute() else ROOT / p

class _Paths:
    def __init__(self):
        self._raw = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    def __getattr__(self, key: str) -> Path:
        if key.startswith("_"):
            raise AttributeError(key)
        if key not in self._raw:
            raise KeyError(f"'{key}' is not set in {CONFIG}")
        return _resolve(self._raw[key])

PATHS = _Paths()

def pointers(name: str) -> list[Path]:
    """All folders recorded in logs/<name>.txt (whitespace-separated)."""
    f = ROOT / "logs" / f"{name}.txt"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run the pipeline step that writes it first (see README, 'Run the pipeline').")
    return [_resolve(t) for t in f.read_text().split()]

def pointer(name: str) -> Path:
    """The folder recorded in logs/<name>.txt."""
    return pointers(name)[0]
