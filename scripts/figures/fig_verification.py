"""Figure 3: claim verification (a) and calibration and validation with known answers (b)."""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from common import *
style()
R = {"gray": ("#f1efe8", "#888780", "#2c2c2a"), "kg": ("#fff3df", "#b26b00", "#6e4200"), "purple": ("#eeedfe", "#534ab7", "#3c3489"),
     "teal": ("#e1f5ee", "#0f6e56", "#085041"), "coral": ("#faece7", "#993c1d", "#712b13"), "red": ("#fbe9e7", "#c0392b", "#8e2a1f")}
W_, H_ = 180, 152
fig = plt.figure(figsize=(W_ * MM, H_ * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off")
def box(x, y, w, h, title, lines=(), ramp="gray", lw=0.8, fs=5.6, tfs=6.3):
    f, e, t = R[ramp]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=f, ec=e, lw=lw, zorder=2))
    n = len(lines); top = y + h / 2 + (n * 3.7) / 2
    ax.text(x + w / 2, top + 0.2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=t, zorder=3)
    for j, l in enumerate(lines): ax.text(x + w / 2, top - 3.9 - j * 3.7, l, ha="center", va="center", fontsize=fs, color=t, zorder=3)
def diamond(xc, yc, w, h, text, ramp="teal"):
    f, e, t = R[ramp]
    ax.add_patch(Polygon([(xc - w / 2, yc), (xc, yc + h / 2), (xc + w / 2, yc), (xc, yc - h / 2)], closed=True, fc=f, ec=e, lw=0.8, zorder=2))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=5.7, fontweight="bold", color=t, zorder=3, linespacing=1.1)
def arr(pts, col="#5f5e5a", ls="-"):
    xs, ys = zip(*pts)
    if len(pts) > 2: ax.plot(xs[:-1], ys[:-1], color=col, lw=0.8, zorder=1, ls=ls)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6.5, lw=0.8, color=col, shrinkA=0, shrinkB=0, zorder=1, linestyle=ls))
def lab(x, y, t): ax.text(x, y, t, fontsize=5.6, color=INK2, ha="center", va="center")
# ---------------- panel a
ax.text(2, 150, "a", fontsize=10, fontweight="bold", va="top"); ax.text(7, 150, "Checking one claim", fontsize=7.5, fontweight="bold", va="top")
box(30, 128, 70, 12, "Typed claim from the LLM", ["body part or cell S, third, direction s, copied value, sentence"], "purple")
arr([(65, 128), (65, 123)])
box(22, 109, 86, 14, "Narration check", ["do the part, third, direction and copied value match the evidence the LLM saw?", "verdict: ok, or error type H1\u2013H5 (reported with the claim)"], "teal")
arr([(65, 109), (65, 105)])
box(18, 92, 94, 13, "Intervention on the KG-NAR classifier", ["move part S to the runner-up's typical pose:   $\\Delta_S = s\\,[\\,m(x) - m(x_{S\\leftarrow r})\\,]$"], "teal", lw=1.1)
arr([(65, 92), (65, 88)])
box(8, 73, 120, 15, "Tier of the effect", ["contradicted: $\\Delta_S \\leq -0.2$     negligible: $|\\Delta_S| < 0.2$     supported: $\\Delta_S \\geq 0.2$",
                                              "key: $\\Delta_S$ above the 95th percentile of 50 displacement-matched random sets"], "teal")
arr([(65, 73), (65, 69)])
diamond(65, 62, 40, 13, "Conformal filter:\n$\\Delta_S \\geq \\hat\\tau$ ?")
arr([(45, 62), (37, 62), (37, 53)]); arr([(85, 62), (93, 62), (93, 53)]); lab(41, 64, "yes"); lab(89, 64, "no")
box(18, 42, 38, 11, "Verified claim", ["shown with its effect"], "teal", lw=1.2)
box(74, 42, 38, 11, "Not verified", ["shown with the reason"], "red")
arr([(100, 134), (157, 134), (157, 122)]); lab(140, 136, "in parallel")
box(134, 96, 44, 26, "Movement check", ["parse movement words, e.g.", "'wrist raised', 'leans forward'", "map them to a KG-NAR concept", "compare with class-typical values"], "kg", lw=1.1)
arr([(156, 96), (156, 88)])
box(137, 76, 38, 12, "Movement verdict", ["supported, borderline", "or contradicted"], "kg")
# ---------------- panel b
ax.plot([2, 178], [37, 37], color=GRID, lw=0.8)
ax.text(2, 35, "b", fontsize=10, fontweight="bold", va="top"); ax.text(7, 35, "Calibration and validation with known answers", fontsize=7.5, fontweight="bold", va="top")
box(4, 4, 36, 23, "Calibration probes", ["held-out participants", "edited part is the", "known cause"], "coral")
arr([(40, 15.5), (45, 15.5)])
box(45, 4, 36, 23, "Score per probe", ["largest $\\Delta$ over the", "cells of the cause"], "coral")
arr([(81, 15.5), (86, 15.5)])
box(86, 4, 40, 23, "Threshold", ["$\\hat\\tau$ = the $\\lfloor\\alpha(n+1)\\rfloor$-th", "smallest score", "cause kept with", "probability $\\geq 1-\\alpha$"], "coral")
box(132, 4, 46, 23, "Known-answer tests", ["probes on test participants", "planted-reliance classifiers", "keypoints-only LLM"], "coral")
save(fig, "fig_verification")
