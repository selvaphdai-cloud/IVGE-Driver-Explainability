"""Figure 2: architecture of the framework, column by column. KG-NAR columns (grounding, recognition, evidence and narration)
are highlighted; the grounding column shows real keypoints coloured by body-part group (Drive&Act clip 6152, State Farm image 11635)."""
import sys
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *
sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.pose_edit import ASPECT
style()
R = {"gray": ("#f1efe8", "#888780", "#2c2c2a"), "kg": ("#fff3df", "#b26b00", "#6e4200"), "purple": ("#eeedfe", "#534ab7", "#3c3489"),
     "teal": ("#e1f5ee", "#0f6e56", "#085041"), "dark": ("#e1f5ee", "#085041", "#085041")}
P_HEAD, P_RA, P_LA, P_TOR = "#6a4ce2", "#00b894", "#f2a600", "#8c8c8c"
W_, H_ = 180, 120
fig = plt.figure(figsize=(W_ * MM, H_ * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off")
cw, gap, x0, yb, yt = 23.8, 1.6, 2.0, 3.0, 101.0
X = [x0 + i * (cw + gap) for i in range(7)]
def column(i, title, ramp, items, lw=0.9):
    f, e, t = R[ramp]; x = X[i]
    ax.add_patch(FancyBboxPatch((x, yb), cw, yt - yb, boxstyle="round,pad=0,rounding_size=1.8", fc=f, ec=e, lw=lw, zorder=1))
    ax.add_patch(FancyBboxPatch((x, yt - 11), cw, 11, boxstyle="round,pad=0,rounding_size=1.8", fc=e, ec=e, lw=0, zorder=2))
    ax.text(x + cw / 2, yt - 5.5, title, ha="center", va="center", fontsize=6.2, fontweight="bold", color="white", zorder=3, linespacing=1.15)
    for (y, h, head, lines) in items:
        ax.add_patch(FancyBboxPatch((x + 1.4, y), cw - 2.8, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=e, lw=0.5, zorder=2))
        ax.text(x + cw / 2, y + h - 3.0, head, ha="center", va="center", fontsize=5.7, fontweight="bold", color=t, zorder=3)
        for j, l in enumerate(lines): ax.text(x + cw / 2, y + h - 7.0 - j * 3.5, l, ha="center", va="center", fontsize=5.1, color=t, zorder=3)
def stack(heads, top=88.0, bottom=5.0):
    n = len(heads); h = (top - bottom - (n - 1) * 2.0) / n
    return [(top - (k + 1) * h - k * 2.0, h, hd, ln) for k, (hd, ln) in enumerate(heads)]
column(0, "Data", "gray", stack([("Drive&Act", ["3D pose clips,", "35 activities,", "15 drivers"]), ("State Farm", ["RGB images,", "10 classes,", "26 drivers"]),
                                 ("Custom Collected", ["Dataset: dashcam", "frames, 1 driver,", "external test"]), ("Splits", ["participant-", "disjoint; random", "split as a check"])]))
column(1, "KG-NAR\ngrounding", "kg", [(5.0, 26, "Concepts", ["4 parts × 3 thirds", "(Drive&Act)", "8 groups", "(State Farm)", "12–13 pose concepts"])], lw=1.3)
column(2, "KG-NAR\nrecognition", "kg", stack([("Features", ["168 (Drive&Act)", "285 (State Farm)", "missing imputed"]), ("Classifier", ["logistic regression", "or MLP 256–128,", "then frozen"]),
                                              ("Output", ["prediction ŷ,", "runner-up r,", "margin m(x)"]), ("Image baseline", ["frozen MobileNet-", "V3-Small features,", "fusion; State Farm"])]), lw=1.3)
column(3, "KG-NAR evidence\nand narration", "kg", stack([("Reference", ["median pose", "of class r"]), ("Shapley φ", ["per body part", "and per third"]),
                                                       ("Template", ["slots filled", "from evidence", "fixed sentence"]), ("Masking test", ["effect of the", "cited parts"])]), lw=1.3)
column(4, "IVGE\ngeneration", "purple", stack([("Prompt", ["KG-NAR evidence", "and concepts", "no images"]), ("Schema", ["part, third,", "basis, value,", "class, sentence"]),
                                               ("Local LLM", ["qwen3.6 or", "gemma4", "temperature 0"])]))
column(5, "IVGE\nverification", "teal", stack([("Narration", ["claim fields", "vs evidence"]), ("Model check", ["move part to", "runner-up pose", "effect Δ"]),
                                               ("Thresholds", ["matched null,", "conformal τ"]), ("Movement", ["claim vs KG-NAR", "concepts"])]), lw=1.1)
column(6, "Output", "dark", stack([("Verified", ["claims that pass", "with effect Δ"]), ("Rejected", ["claims with", "the reason"]), ("Validation", ["probes, planted", "reliance,", "keypoints-only"])]), lw=1.1)
for i in range(6):
    ax.add_patch(FancyArrowPatch((X[i] + cw + 0.1, 52), (X[i + 1] - 0.1, 52), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#5f5e5a", zorder=4))
def bracket(i0, i1, label, ramp):
    f, e, t = R[ramp]; xa, xb = X[i0], X[i1] + cw
    ax.plot([xa, xa, xb, xb], [yt + 1.5, yt + 4, yt + 4, yt + 1.5], color=e, lw=1.2)
    ax.text((xa + xb) / 2, yt + 5.5, label, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=t)
bracket(1, 3, "KG-NAR: keypoint-grounded concepts, evidence and narration", "kg")
bracket(4, 5, "IVGE: generate, then verify", "purple")
# insets in the grounding column
def inset(y0, h):
    return fig.add_axes([(X[1] + 1.6) / W_, y0 / H_, (cw - 3.2) / W_, h / H_])
d = dna.load(with_seq=True); J = {j: i for i, j in enumerate(dna.JOINTS)}; S = d.seq[6152]
DE = [(("nose", "rEye"), P_HEAD), (("nose", "lEye"), P_HEAD), (("rEye", "rEar"), P_HEAD), (("neck", "nose"), P_HEAD), (("neck", "rShoulder"), P_TOR), (("neck", "lShoulder"), P_TOR),
      (("rShoulder", "rElbow"), P_RA), (("rElbow", "rWrist"), P_RA), (("lShoulder", "lElbow"), P_LA), (("lElbow", "lWrist"), P_LA), (("neck", "midHip"), P_TOR), (("midHip", "rHip"), P_TOR), (("midHip", "lHip"), P_TOR)]
a1 = inset(61, 25)
for (p, q), c in DE:
    pa, pb = S[15, J[p]], S[15, J[q]]
    if np.isfinite(pa).all() and np.isfinite(pb).all(): a1.plot([pa[0], pb[0]], [pa[1], pb[1]], color=c, lw=1.3, solid_capstyle="round")
a1.set_aspect("equal"); a1.axis("off"); a1.set_title("Drive&Act 3D pose", fontsize=5.2, color=R["kg"][2], pad=0.5)
from ivge.paths import PATHS; REL = PATHS.state_farm_features
body = np.load(REL / "body.npy", mmap_mode="r"); face = np.load(REL / "face.npy", mmap_mode="r"); hands = np.load(REL / "hands.npy", mmap_mode="r")
BI = {k: i for i, k in enumerate((0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))}
T = lambda a: np.asarray(a)[..., :2] * np.array([ASPECT, -1.0]); i = 11635; b = np.array(body[i]); P = T(b); vis = b[:, 3] >= 0.3
E = [((11, 12), P_TOR), ((12, 14), P_RA), ((14, 16), P_RA), ((16, 18), P_RA), ((16, 20), P_RA), ((16, 22), P_RA), ((11, 13), P_LA), ((13, 15), P_LA), ((15, 17), P_LA), ((15, 19), P_LA), ((9, 10), P_HEAD), ((7, 0), P_HEAD), ((8, 0), P_HEAD)]
a2 = inset(33, 25)
for (p, q), c in E:
    if vis[BI[p]] and vis[BI[q]]: a2.plot(*zip(P[BI[p]], P[BI[q]]), color=c, lw=1.2, solid_capstyle="round")
fc = np.array(face[i]); a2.plot(*T(fc).T, ".", ms=0.8, color=P_HEAD)
HE = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
for h_, c in ((0, P_LA), (1, P_RA)):
    hh = np.array(hands[i, h_])
    if np.isfinite(hh[:, 0]).all():
        Hp = T(hh)
        for p, q in HE: a2.plot(*zip(Hp[p], Hp[q]), color=c, lw=0.5)
a2.set_aspect("equal"); a2.axis("off"); a2.set_title("State Farm 2D keypoints", fontsize=5.2, color=R["kg"][2], pad=0.5)
save(fig, "fig_architecture")
