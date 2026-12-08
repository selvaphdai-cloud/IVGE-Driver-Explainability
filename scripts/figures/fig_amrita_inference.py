"""Figure 13: inference on Custom Collected Dataset frames: camera frame with keypoints, the KG-NAR evidence the LLM saw and the LLM's claims with the
narration and model-check verdicts. Rows are listed in configs/custom_inference_selection.json:
[{"tag": "a", "set": "mlp_fold0", "key": "3", "llm": "qwen3.6_v4", "title": "..."}]"""
from __future__ import annotations
import json, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from common import style, save, MM, INK, INK2, GRID, C_QWEN, C_GEMMA, C_INTERV
import matplotlib.pyplot as plt

from common import ROOT, pointer as _ptr, PATHS
from ivge import custom as amrita  # noqa: E402
from ivge.pose_edit import class_targets, move_arm, move_head  # noqa: E402
from ivge.state_farm import load as load_sf  # noqa: E402
ITEMS = _ptr("custom_llm_items_dir")
C_BAD = "#c0392b"; GRAY = "#8a8a8a"
NAMES = {0: "safe driving", 1: "texting right", 2: "phone call right", 3: "texting left", 4: "phone call left", 5: "operating radio", 6: "drinking",
         7: "reaching behind", 8: "hair and makeup", 9: "talking to passenger"}
SG = ["head_pose_points", "face_mesh", "right_arm", "right_hand_landmarks", "left_arm", "left_hand_landmarks", "shoulders", "image_quality_flags"]
SGL = {"head_pose_points": "head points", "face_mesh": "face mesh", "right_arm": "right arm", "right_hand_landmarks": "right hand", "left_arm": "left arm",
       "left_hand_landmarks": "left hand", "shoulders": "shoulders", "image_quality_flags": "quality flags"}
BI = {k: i for i, k in enumerate((0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))}
GE = {"shoulders": [(11, 12)], "right_arm": [(12, 14), (14, 16), (16, 18), (16, 20), (16, 22)], "left_arm": [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21)],
      "head_pose_points": [(0, 7), (0, 8), (9, 10)]}
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
HAND_OF = {"left_hand_landmarks": 0, "right_hand_landmarks": 1}
CROP = (0, 0, 1150, 930)
def tier_col(t): return C_INTERV if t in ("key", "supported") else C_BAD if t == "contradicted" else INK2

def bars(fig, rect, ev):
    ax = fig.add_axes(rect); gm = {g["group"]: g for g in ev["groups"]}
    V = np.array([gm[g]["contribution_to_prediction_vs_runner_up"] + gm[g]["contribution_from_missing_detections"] for g in SG])
    ax.barh(range(8), V, color=[C_QWEN if v >= 0 else C_GEMMA for v in V], height=0.65); ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(8)); ax.set_yticklabels([SGL[g] for g in SG], fontsize=5.3); ax.invert_yaxis(); ax.tick_params(axis="x", labelsize=5.0, length=2); ax.tick_params(axis="y", length=0)
    vm = max(np.abs(V).max(), 0.5) * 1.7; ax.set_xlim(-vm, vm)
    for k, v in enumerate(V): ax.text(v + (0.05 if v >= 0 else -0.05) * vm, k, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=4.8, color=INK)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("Evidence the\nLLM saw\n(log-odds)", fontsize=5.6, loc="left", pad=2, fontweight="bold")
    ax.text(0.0, -0.11, "blue: toward prediction\norange: toward runner-up", transform=ax.transAxes, fontsize=4.9, color=INK2, va="top")

class Card:
    XN, XM = 0.70, 0.80
    def __init__(s, fig, rect): s.ax = fig.add_axes(rect); s.ax.axis("off"); s.ax.set_xlim(0, 1); s.ax.set_ylim(0, 1); s.y = 0.985
    def header(s, txt, col):
        a = s.ax; a.text(0, s.y, txt, fontsize=5.9, fontweight="bold", color=col, va="top")
        a.text(s.XN, s.y, "narration", fontsize=5.0, color=INK2, va="top"); a.text(s.XM, s.y, "model check", fontsize=5.0, color=INK2, va="top"); s.y -= 0.075
    def line(s, no, text, narr, tier, effect):
        lines = textwrap.wrap(f"{no}. “{text}”", 64)[:3]
        eff = "" if effect is None or not np.isfinite(effect) else f" {effect:+.1f}"
        a = s.ax; a.text(0, s.y, "\n".join(lines), fontsize=5.3, va="top", color=INK, linespacing=1.12)
        a.text(s.XN, s.y, narr, fontsize=5.3, va="top", color=INK); a.text(s.XM, s.y, f"{tier}{eff}", fontsize=5.3, va="top", color=tier_col(tier))
        s.y -= 0.052 * len(lines) + 0.022

def draw_pose(ax, b, h, hi, ghost=None, ghost_side=None):
    vis = b[:, 3] >= 0.3; p = b[:, :2] * np.array([1920, 1080])
    if ghost is not None:
        g = ghost[:, :2] * np.array([1920, 1080]); gv = ghost[:, 3] >= 0.3
        for a_, c_ in GE[f"{ghost_side}_arm"]:
            if gv[BI[a_]] and gv[BI[c_]]: ax.plot(*zip(g[BI[a_]], g[BI[c_]]), color="#222222", lw=2.4, solid_capstyle="round"); ax.plot(*zip(g[BI[a_]], g[BI[c_]]), color="white", lw=1.2, ls=(0, (2, 1.5)))
    edited = f"{ghost_side}_arm" if ghost is not None else None
    for grp, edges in GE.items():
        col = hi.get(grp, "#2b2b2b" if grp == edited else GRAY); lw = 2.0 if (grp in hi or grp == edited) else 1.1
        for a_, c_ in edges:
            if vis[BI[a_]] and vis[BI[c_]]: ax.plot(*zip(p[BI[a_]], p[BI[c_]]), color="white", lw=lw + 1.2, solid_capstyle="round"); ax.plot(*zip(p[BI[a_]], p[BI[c_]]), color=col, lw=lw, solid_capstyle="round")
    for grp, k in HAND_OF.items():
        hh = h[k]
        if np.isfinite(hh[:, 0]).all():
            hp = hh[:, :2] * np.array([1920, 1080])
            for a_, c_ in HAND_EDGES: ax.plot(*zip(hp[a_], hp[c_]), color=hi.get(grp, GRAY), lw=0.8 if grp in hi else 0.5)

def main():
    style(); sel = json.loads((ROOT / "configs/custom_inference_selection.json").read_text()); n = len(sel)
    am_raw = amrita.load("as_extracted"); am_h = amrita.load("harmonised"); sf = None
    HROW = 1.0 / n; fig = plt.figure(figsize=(180 * MM, 62 * MM * n))
    for r, spec in enumerate(sel):
        top = 1 - r * HROW; d = ITEMS / spec["set"]; kind, fold = spec["set"].split("_fold"); fold = int(fold)
        ev = next(e for e in map(json.loads, (d / "evidence.jsonl").read_text().splitlines()) if str(e["probe_id"]) == str(spec["key"]))
        C = pd.read_csv(d / f"verify_{spec['llm']}" / "claims.csv"); C = C[C.key.astype(str) == str(spec["key"])].sort_values("claim_no")
        i = ev["amrita_index"]; b, h = am_raw.raw["body"][i].copy(), am_raw.raw["hands"][i].copy(); ghost = None; side = None
        if "probe_truth" in ev:
            if sf is None: sf = load_sf()
            pt = ev["probe_truth"]; tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold); tg = class_targets(sf.raw["body"], sf.y, tr)[pt["target_class"]]
            bh, hh = am_h.raw["body"][i], am_h.raw["hands"][i]
            if pt["edit"] == "move_head": b1, _, _ = move_head(bh, am_h.raw["face"][i], tg); h1 = hh
            else: side = pt["edit"].split("_")[1]; b1, h1, _ = move_arm(bh, hh, side, tg)
            ghost = b.copy(); b = b1.copy(); h = h1.copy(); b[:, 0] /= amrita.K_ASPECT; h[..., 0] /= amrita.K_ASPECT
        hi = {}
        sup = C[(C.kind == "support") & (C.sign == 1)]
        if len(sup) and sup.tier.iloc[0] in ("key", "supported"): hi[sup.group.iloc[0]] = C_QWEN
        for g in C[C.tier == "contradicted"].group: hi[g] = C_BAD
        pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]; clfn = "perceptron" if kind == "mlp" else "logistic regression"
        fig.text(0.004, top - 0.004, spec["tag"], fontsize=9.5, fontweight="bold", va="top")
        fig.text(0.026, top - 0.006, f"{spec['title']}  Annotated: {NAMES[ev['true_class']]}.  Predicted: {pn} (p = {ev['prediction']['probability']:.2f}); runner-up: {rn}.  State Farm {clfn}, fold {fold}.",
                 fontsize=6.0, va="top", fontweight="bold")
        ax = fig.add_axes([0.004, top - HROW + 0.03 * 1, 0.30, HROW - 0.085]); ax.imshow(Image.open(amrita.IMAGES / ev["image"]).convert("RGB").crop(CROP))
        draw_pose(ax, b, h, hi, ghost, side); ax.set_xlim(0, CROP[2]); ax.set_ylim(CROP[3], 0); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_color(GRID)
        note = "Camera frame (not seen by the model) with the keypoints the classifier receives." if ghost is None else \
               f"Camera frame before the edit. Skeleton: the edited pose the classifier receives; the {side} arm was moved toward {NAMES[ev['probe_truth']['target_class']]} (dashed: before the edit)."
        ax.text(0, -0.02, textwrap.fill(note, 72), transform=ax.transAxes, fontsize=4.9, color=INK2, va="top")
        bars(fig, [0.385, top - HROW + 0.07 * 1, 0.085, HROW - 0.14], ev)
        cd = Card(fig, [0.50, top - HROW + 0.01, 0.50, HROW - 0.045]); cd.header("LLM explanation (qwen3.6), checked claim by claim", C_QWEN)
        for c in C.itertuples():
            narr = "ok" if c.narration == "consistent" else ("n/a" if not isinstance(c.narration, str) else c.narration.replace("_", " "))
            if c.kind == "not_detected": narr = "ok" if c.status == "correct" else "wrong"
            cd.line(int(c.claim_no) + 1, c.text, narr, c.tier, c.effect)
        if cd.y < 0: print("WARNING card overflow", spec, round(cd.y, 3))
    save(fig, "fig_amrita_inference"); print("saved")

if __name__ == "__main__":
    main()
