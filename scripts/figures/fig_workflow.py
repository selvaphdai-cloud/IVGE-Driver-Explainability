"""Figure 1: workflow of the proposed framework. KG-NAR (keypoint-grounded concepts, evidence and narration) feeds IVGE
(generative explanation verified against the model). Boxes numbered in processing order."""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *
style()
R = {"gray": ("#f1efe8", "#888780", "#2c2c2a"), "kg": ("#fff3df", "#b26b00", "#6e4200"), "purple": ("#eeedfe", "#534ab7", "#3c3489"),
     "teal": ("#e1f5ee", "#0f6e56", "#085041"), "coral": ("#faece7", "#993c1d", "#712b13")}
W_, H_ = 180, 150
fig = plt.figure(figsize=(W_ * MM, H_ * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off")
def box(x, y, w, h, num, title, lines, ramp, lw=0.8, fs=5.6):
    f, e, t = R[ramp]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=f, ec=e, lw=lw, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 7.2), w, 7.2, boxstyle="round,pad=0,rounding_size=1.6", fc=e, ec=e, lw=0, zorder=3))
    ax.text(x + 2, y + h - 3.6, f"{num}  {title}" if num else title, ha="left", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=4)
    for i, l in enumerate(lines):
        cont = l.startswith("  ")
        ax.text(x + (4.6 if cont else 2.2), y + h - 10.6 - i * 4.15, l.strip() if cont else "• " + l, ha="left", va="center", fontsize=fs, color=t, zorder=4)
def arr(p, q, col="#5f5e5a", ls="-", lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, linestyle=ls, shrinkA=0, shrinkB=0, zorder=1))
def container(x, y, w, h, label, ramp, pos=None):
    f, e, t = R[ramp]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5", fc="none", ec=e, lw=1.1, ls=(0, (4, 2)), zorder=0))
    if pos is None: ax.text(x + 3, y + h + 1.4, label, ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=t)
    else: ax.text(pos[0], pos[1], label, ha="left", va="top", fontsize=7.2, fontweight="bold", color=t, linespacing=1.3)
# row 1
ytop, h1 = 98, 38; xs = [3, 38.5, 74, 109.5, 145]; w1 = 32
box(xs[0], ytop, w1, h1, "1", "Input data", ["Drive&Act: 3D pose", "  clips, 15 drivers", "State Farm: 22,424", "  images, 26 drivers", "Custom Collected", "  Dataset: 691 frames"], "gray")
box(xs[1], ytop, w1, h1, "2", "Keypoints", ["triangulated 3D pose", "  (Drive&Act)", "MediaPipe body, face", "  and hands (State", "  Farm and custom)", "detection flags"], "kg")
box(xs[2], ytop, w1, h1, "3", "Grounding", ["body-centred or torso", "  normalisation", "body-part groups", "pose concepts: wrist", "  height, reach, head", "  turn, lean"], "kg")
box(xs[3], ytop, w1, h1, "4", "Recognition", ["participant-disjoint", "  splits", "logistic regression", "  or MLP, then frozen", "random-split", "  leakage check"], "kg")
box(xs[4], ytop, w1, h1, "5", "Evidence", ["contrastive Shapley per", "  body part and third", "structured slots and", "  template sentence", "explanation-cited", "  masking test"], "kg")
for a, b in zip(xs[:-1], xs[1:]): arr((a + w1, ytop + h1 / 2), (b, ytop + h1 / 2))
container(36.5, 95, 142.5, 45, "KG-NAR  ·  keypoint-grounded concepts, evidence and narration", "kg")
# row 2
y2, h2 = 44, 38
box(140, y2, 37, h2, "6", "Explanation", ["local LLM (qwen3.6,", "  gemma4), temp. 0", "input: KG-NAR evidence", "  and concepts only", "output: typed JSON", "  claims"], "purple", lw=0.9)
f, e, t = R["teal"]
ax.add_patch(FancyBboxPatch((50, y2), 82, h2, boxstyle="round,pad=0,rounding_size=1.6", fc=f, ec=e, lw=1.2, zorder=2))
ax.add_patch(FancyBboxPatch((50, y2 + h2 - 7.2), 82, 7.2, boxstyle="round,pad=0,rounding_size=1.6", fc=e, ec=e, lw=0, zorder=3))
ax.text(52, y2 + h2 - 3.6, "7  Claim verification", ha="left", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=4)
for i, (tt, ll) in enumerate((("Narration check", ["claim vs the", "evidence it saw"]), ("Model check", ["intervene on the", "classifier; matched", "null; conformal τ"]),
                               ("Movement check", ["claim vs KG-NAR", "pose concepts"]))):
    xx = 52.5 + i * 26.3
    ax.add_patch(FancyBboxPatch((xx, y2 + 3), 24, 25, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=e, lw=0.6, zorder=3))
    ax.text(xx + 12, y2 + 24, tt, ha="center", va="center", fontsize=5.9, fontweight="bold", color=t, zorder=4)
    for j, l in enumerate(ll): ax.text(xx + 12, y2 + 18.5 - j * 4.0, l, ha="center", va="center", fontsize=5.4, color=t, zorder=4)
box(3, y2, 39, h2, "9", "Verified explanation", ["claims that pass,", "  each with its effect", "rejected claims with", "  the reason", "audit trail per", "  sentence"], "teal", lw=1.2)
arr((161.5, ytop), (161.5, y2 + h2)); ax.text(163, 91, "evidence", fontsize=5.6, color=INK2, va="center")
arr((140, y2 + h2 / 2), (132, y2 + h2 / 2)); arr((50, y2 + h2 / 2), (42, y2 + h2 / 2))
arr((90, ytop), (90, y2 + h2), col=R["kg"][1], ls=(0, (3, 2)))
ax.text(91.5, 91, "classifier, reference pose and concepts", fontsize=5.6, color=R["kg"][2], va="center")
# row 3
box(50, 6, 82, 30, "8", "Calibration and validation with known answers", ["conformal threshold calibrated on held-out participants", "known-cause probes: arm or head moved, decision flips",
                                                                                  "planted-reliance classifiers: only one usable body part", "keypoints-only LLM: no model evidence"], "coral", fs=5.6)
arr((91, 36), (91, y2)); ax.text(92.5, 40, "calibrates and tests", fontsize=5.6, color=R["coral"][2], va="center")
container(47.5, 3, 131.5, 82, "IVGE\ngenerative explanation\nverified against\nthe model", "purple", pos=(137, 34))
# legend
for i, (r, lab) in enumerate((("gray", "data"), ("kg", "KG-NAR"), ("purple", "LLM"), ("teal", "checks by code"), ("coral", "validation"))):
    f, e, t = R[r]; yy = 34 - i * 6
    ax.add_patch(FancyBboxPatch((5, yy - 1.6), 3.4, 3.2, boxstyle="round,pad=0,rounding_size=0.5", fc=f, ec=e, lw=0.7)); ax.text(10.5, yy, lab, fontsize=6, va="center", color=INK2)
save(fig, "fig_workflow")
