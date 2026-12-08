"""Shared settings and loaders for the paper figures. All numbers are read from the result folders named below; nothing is recomputed
except the share of groups in a conformal set (set size / number of groups)."""
from __future__ import annotations
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[2]          # repository root
sys.path.insert(0, str(ROOT / "src"))
from ivge.paths import PATHS, pointer, pointers  # noqa: E402
RES = ROOT / "results"; OUT = ROOT / "figures"; OUT.mkdir(parents=True, exist_ok=True)
class _Lazy(dict):
    """Result files located through logs/<pointer>.txt when first used."""
    def __getitem__(self, k):
        name, rel = dict.__getitem__(self, k); return pointer(name) / rel
SRC = _Lazy({
    "dna_llm": ("current_dna_llm_summary", "summary.csv"),
    "dna_d0": ("current_dna_llm_summary_d0", "summary.csv"),
    "dna_d0_model": ("current_dna_llm_summary_d0", "model_check_by_tag.csv"),
    "dna_top1": ("current_dna_cause_sets", "top1_summary.csv"),
    "dna_conf": ("current_dna_cause_sets", "conformal_summary.csv"),
    "sf_top1": ("current_conformal", "top1_by_score.csv"),
    "sf_conf": ("current_conformal", "summary.csv"),
    "masking": ("current_masking_ablation", "summary.json"),
    "movement": ("current_dna_movement_check", "summary.csv"),
    "movement_x": ("current_dna_movement_check", "crosstab_movement_vs_model.csv"),
})
# colours (validated with the dataviz palette validator, light mode, all pairs within each figure)
C_QWEN, C_GEMMA, C_TEMPLATE, C_D0 = "#257de0", "#f47230", "#00b894", "#f2a600"
C_INTERV, C_CONTRAST, C_POP = "#6a4ce2", "#008a17", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MM = 1 / 25.4

def style():
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})

def ci(s):
    """'0.701 (0.673-0.723) n=..' -> (0.701, 0.673, 0.723)"""
    m = re.match(r"\s*([-\d.]+)\s*\(([-\d.]+)-([-\d.]+)\)", str(s))
    if not m: return float(str(s).split()[0]), None, None
    return tuple(float(v) for v in m.groups())

def panel_label(ax, s, x=-0.18, y=1.08):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
