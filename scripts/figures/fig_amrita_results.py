"""Figure 12: Custom Collected Dataset external test: example frames with keypoints, what the State Farm MLP relies on, conformal coverage under the
camera change, and planted-reliance false acceptance. Numbers are read from the stage-3 result folders (logs/custom_*_dir.txt)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from common import style, save, MM, INK, INK2, GRID, C_INTERV, ci, panel_label, RES
import matplotlib.pyplot as plt

from common import ROOT, pointer as _ptr, PATHS
cur = lambda n: _ptr(f"custom_{n}_dir")
IMG = PATHS.custom_images
C_SF, C_AM, C_RE, C_EFF = "#8c8c8c", "#f47230", "#257de0", "#bdbdbd"
NAMES = {0: "safe driving", 1: "texting right", 2: "phone call right", 3: "texting left", 4: "phone call left", 5: "operating radio", 6: "drinking",
         7: "reaching behind", 8: "hair and makeup", 9: "talking to passenger"}
GL = {"head_pose_points": "head points", "face_mesh": "face mesh", "right_arm": "right arm", "right_hand_landmarks": "right hand", "left_arm": "left arm",
      "left_hand_landmarks": "left hand", "shoulders": "shoulders", "image_quality_flags": "image-quality flags"}
ORDER = ["image_quality_flags", "right_arm", "face_mesh", "head_pose_points", "shoulders", "left_arm", "right_hand_landmarks", "left_hand_landmarks"]
BI = {k: i for i, k in enumerate((0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))}
PART = {"head": ("#6a4ce2", [(0, 7), (0, 8), (9, 10)]), "torso": ("#8c8c8c", [(11, 12)]),
        "right": ("#00b894", [(12, 14), (14, 16), (16, 18), (16, 20), (16, 22)]), "left": ("#f2a600", [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21)])}
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
FRAMES = ["c2 - talking on the phone right/Video 7_142.jpg", "c1 - texting right/Video 7_139.jpg", "c6 - drinking/Video 8_167.jpg", "c8 - hair and makeup/Video 7_018.jpg"]
CROP = (0, 0, 1150, 930)   # driver side of the frame; removes the passenger seat and the date/time/GPS overlay

def frame_tile(ax, rel, meta, body, hands, pred):
    i = int(meta.index[meta.relative_path == rel][0]); im = Image.open(IMG / rel).convert("RGB").crop(CROP)
    ax.imshow(im); b = body[i].copy(); vis = b[:, 3] >= 0.3; p = b[:, :2] * np.array([1920, 1080])
    for col, edges in PART.values():
        for a_, c_ in edges:
            if vis[BI[a_]] and vis[BI[c_]]: ax.plot(*zip(p[BI[a_]], p[BI[c_]]), color="white", lw=2.6, solid_capstyle="round"); ax.plot(*zip(p[BI[a_]], p[BI[c_]]), color=col, lw=1.4, solid_capstyle="round")
    for k, col in ((0, "#f2a600"), (1, "#00b894")):   # hand landmarks coloured like the arm of the same label
        h = hands[i, k]
        if np.isfinite(h[:, 0]).all():
            hp = h[:, :2] * np.array([1920, 1080])
            for a_, c_ in HAND_EDGES: ax.plot(*zip(hp[a_], hp[c_]), color=col, lw=0.6)
    ax.set_xlim(0, CROP[2]); ax.set_ylim(CROP[3], 0); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GRID)
    r = pred.loc[i]
    ax.set_title(f"Annotated: {NAMES[int(meta.class_label[i][1:])]}", fontsize=6.0, loc="left", pad=8, fontweight="bold")
    ax.text(0, 1.012, f"Predicted: {NAMES[int(r.pred)]} (p = {r.p_pred:.2f})", transform=ax.transAxes, fontsize=5.6, color=C_AM if int(r.pred) != int(r.true) else INK, va="bottom")

def main():
    style(); fig = plt.figure(figsize=(180 * MM, 128 * MM))
    meta = pd.read_csv(PATHS.custom_features / "metadata.csv", dtype=str, keep_default_na=False)
    body = np.load(PATHS.custom_features / "body.npy"); hands = np.load(PATHS.custom_features / "hands.npy")
    PR = pd.read_csv(cur("recognition") / "predictions.csv")
    pred = PR[(PR.aspect == "harmonised") & (PR.clf == "mlp") & (PR.fold == 0)].set_index("sample_index")
    W = 0.235
    for k, rel in enumerate(FRAMES):
        ax = fig.add_axes([0.01 + k * 0.25, 0.585, W, 0.355]); frame_tile(ax, rel, meta, body, hands, pred)
        if k == 0: panel_label(ax, "a", x=-0.05, y=1.13)
    fig.text(0.01, 0.572, "Custom Collected Dataset: dashcam frames (one driver) with the 2D keypoints the State Farm classifier receives (green: right arm and hand; amber: left; purple: head). "
             "Predictions: perceptron trained on State Farm (fold 0); orange marks a wrong prediction.", fontsize=5.6, color=INK2, va="top")
    # b: what the MLP relies on
    C = pd.concat([pd.read_csv(f) for f in sorted(cur("checks").glob("checks_*_mlp_fold*.csv"))]); C["key"] = C.tier.eq("key")
    K = C.groupby(["dataset", "group"]).key.mean().unstack(0).loc[ORDER]
    ax = fig.add_axes([0.085, 0.08, 0.235, 0.39]); y = np.arange(len(ORDER))
    ax.barh(y - 0.19, K.state_farm * 100, height=0.36, color=C_SF, label="State Farm test drivers")
    ax.barh(y + 0.19, K.amrita * 100, height=0.36, color=C_AM, label="Custom Collected Dataset")
    for yy, v in zip(y, K.amrita * 100): ax.text(v + 1, yy + 0.19, f"{v:.0f}", va="center", fontsize=5.2, color=INK)
    for yy, v in zip(y, K.state_farm * 100): ax.text(v + 1, yy - 0.19, f"{v:.0f}", va="center", fontsize=5.2, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([GL[g] for g in ORDER]); ax.invert_yaxis(); ax.set_xlim(0, 48); ax.set_xlabel("% of decisions in which the part is key")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="lower right", frameon=False, fontsize=5.6)
    ax.set_title("What the perceptron relies on", pad=4); panel_label(ax, "b", x=-0.42, y=1.04)
    # c: conformal coverage
    R = pd.read_csv(cur("sets") / "summary.csv"); SFc = pd.read_csv(_ptr("current_conformal") / "summary.csv"); SFc = SFc[SFc.score == "interv"]
    ax = fig.add_axes([0.425, 0.08, 0.245, 0.39]); cats = [("logreg", 0.9), ("mlp", 0.9), ("logreg", 0.8), ("mlp", 0.8)]
    for j, (clf, tgt) in enumerate(cats):
        ax.plot([j - 0.38, j + 0.38], [tgt * 100] * 2, ls=(0, (3, 2)), color=INK2, lw=0.7)
        s = SFc[(SFc.classifier == clf) & (np.isclose(SFc.target_coverage, tgt))].iloc[0]; m, lo, hi = ci(s.coverage); sz = ci(s.mean_set_size)[0]
        pts = [(j - 0.22, m, lo, hi, sz, C_SF)]
        for dx, meth, col in ((0.0, "conformal_state_farm_threshold", C_AM), (0.22, "conformal_amrita_recalibrated", C_RE)):
            r = R[(R.analysis == meth) & (R.clf == clf) & np.isclose(R.target, tgt)].iloc[0]; pts.append((j + dx, r.value, r.lo, r.hi, r.mean_set_size, col))
        for x, m, lo, hi, sz, col in pts:
            ax.errorbar(x, m * 100, yerr=[[(m - lo) * 100], [(hi - m) * 100]], fmt="o", ms=3.2, color=col, elinewidth=0.8, capsize=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Logistic\n90%", "Perceptron\n90%", "Logistic\n80%", "Perceptron\n80%"]); ax.set_ylim(58, 96)
    ax.set_ylabel("% of flipped probes covered"); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", color=c, ms=3.2) for c in (C_SF, C_AM, C_RE)], ["State Farm test drivers", "Custom dataset, State Farm threshold", "Custom dataset, recalibrated on other recordings"],
              loc="lower left", frameon=False, fontsize=5.4, handletextpad=0.3)
    ax.text(1.0, -0.20, "Dashed: target coverage. Error bars: 95% CIs.", transform=ax.transAxes, ha="right", fontsize=5.0, color=INK2)
    ax.set_title("Coverage of conformal sets", pad=4); panel_label(ax, "c", x=-0.24, y=1.04)
    # d: planted reliance
    M = json.loads((_ptr("current_masking_ablation") / "summary.json").read_text()); A = json.loads((cur("planted") / "summary.json").read_text())
    rows = [("State Farm", M["state_farm_planted_logreg"]), ("Custom", A["amrita_planted_logreg"]), ("State Farm", M["state_farm_planted_mlp"]), ("Custom", A["amrita_planted_mlp"])]
    ax = fig.add_axes([0.75, 0.08, 0.245, 0.39]); x = np.arange(4)
    e = [r["effect_only"]["false_acceptance_mean"] * 100 for _, r in rows]; n = [r["matched_null"]["false_acceptance_mean"] * 100 for _, r in rows]
    ax.bar(x - 0.19, e, width=0.36, color=C_EFF, label="effect only (masking)"); ax.bar(x + 0.19, n, width=0.36, color=C_INTERV, label="effect and matched null")
    for xx, v in zip(x, e): ax.text(xx - 0.19, v + 0.8, f"{v:.1f}", ha="center", fontsize=5.0, color=INK)
    for xx, v in zip(x, n): ax.text(xx + 0.19, v + 0.8, f"{v:.1f}", ha="center", fontsize=5.0, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=5.8)
    ax.text(0.5, -0.17, "Logistic", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.2, fontweight="bold"); ax.text(2.5, -0.17, "Perceptron", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.2, fontweight="bold")
    ax.set_ylabel("% of false claims accepted"); ax.set_ylim(0, 42); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=False, fontsize=5.4)
    ax.set_title("Planted reliance", pad=4); panel_label(ax, "d", x=-0.24, y=1.04)
    save(fig, "fig_amrita_results"); print("saved")

if __name__ == "__main__":
    main()
