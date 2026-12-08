"""Figure 11: an LLM given keypoints only (no model evidence) vs the same LLM with model evidence, Drive&Act, same 1,200 items.
(a) claims contradicted by the model check; (b) keypoints-only claims: model-check contradiction rate by what the movement check found;
(c) probe precision before and after the conformal filter; (d) window edits: exact body part x third named."""
import numpy as np
from common import *
style()
T = pd.read_csv(SRC["dna_d0"]).set_index("tag"); Mc = pd.read_csv(SRC["dna_d0_model"]).set_index("tag"); X = pd.read_csv(SRC["movement_x"])
SRCS = [("qwen3.6_latest_pd0", "keypoints only", C_D0), ("qwen3.6_latest_pd1", "with model evidence", C_QWEN), ("template_top3", "template", C_TEMPLATE)]
fig, A = plt.subplots(2, 2, figsize=(180 * MM, 108 * MM), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75, "hspace": 0.75}); axes = [A[0, 0], A[0, 1], A[1, 0], A[1, 1]]
ax = axes[0]
for k, (tag, name, c) in enumerate(SRCS):
    m, lo, hi = (100 * v for v in ci(Mc.loc[tag, "contradicted_by_intervention"]))
    ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=c, ecolor=c, elinewidth=1, capsize=1.5); ax.text(hi + 1.2, k, f"{m:.1f}", va="center", fontsize=6)
ax.set_yticks(range(3)); ax.set_yticklabels([s[1] for s in SRCS]); ax.set_ylim(2.6, -0.6); ax.set_xlim(0, 30)
ax.set_xlabel("% of claims"); ax.set_title("a  Claims contradicted by the model check"); ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax = axes[1]; x0 = X[X.tag == "qwen3.6_latest_pd0"].set_index("movement_statements")
rows = [("supported", "all movement statements\nmatch the pose"), ("borderline", "some borderline"), ("contradicted", "a statement contradicted\nby the pose"),
        ("cited measurement nearer claimed class (all)", "cited measurement nearer\nthe claimed class"), ("cited measurement nearer other class (any)", "cited measurement nearer\nthe other class")]
overall = 100 * ci(Mc.loc["qwen3.6_latest_pd0", "contradicted_by_intervention"])[0]
ax.axvline(overall, color=INK2, lw=0.6, ls=(0, (2, 1.5))); ax.text(overall + 0.5, -0.75, f"all claims {overall:.1f}", fontsize=5.6, color=INK2)
for k, (key, lab) in enumerate(rows):
    m, lo, hi = (100 * v for v in ci(x0.loc[key, "model_contradicted"])); n = int(x0.loc[key, "claims"]); y = k + (0.4 if k >= 3 else 0)
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=C_D0, ecolor=C_D0, elinewidth=1, capsize=1.5)
    ax.text(hi + 1.0, y, f"{m:.1f}  (n = {n:,})", va="center", fontsize=5.8)
ax.set_yticks([k + (0.4 if k >= 3 else 0) for k in range(5)]); ax.set_yticklabels([r[1] for r in rows], fontsize=5.9); ax.set_ylim(4.9, -1.0); ax.set_xlim(0, 45)
ax.set_xlabel("% contradicted by the model check"); ax.set_title("b  Keypoints-only claims"); ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax = axes[2]
for k, (tag, name, c) in enumerate(SRCS):
    v = [100 * float(z) for z in T.loc[tag, "probe_precision_all/conf90/conf80"].split("/")][:2]
    ax.plot([0, 1], v, "-o", color=c, ms=3.2, lw=1.2); dy = {0: 0, 1: -1.4, 2: 1.4}[k]
    ax.text(1.06, v[1] + dy, f"{v[1]:.0f}  {name}", va="center", fontsize=5.8); ax.text(-0.08, v[0] + dy, f"{v[0]:.0f}", va="center", ha="right", fontsize=5.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["none", "90%"]); ax.set_xlim(-0.35, 2.1); ax.set_ylim(25, 65); ax.set_xlabel("conformal filter")
ax.set_ylabel("% of claims naming the cause"); ax.set_title("c  Precision on flipped probes"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax = axes[3]
for k, (tag, name, c) in enumerate(SRCS):
    m, lo, hi = (100 * v for v in ci(T.loc[tag, "window_edits_names_cause_cell"]))
    ax.bar(k, m, width=0.62, color=c, edgecolor="white", linewidth=0.6)
    if hi > m: ax.errorbar(k, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
    ax.text(k, max(hi, m) + 1.2, f"{m:.1f}", ha="center", fontsize=5.8)
ax.set_xticks(range(3)); ax.set_xticklabels(["keypoints only", "with model evidence", "template"], fontsize=6.2); ax.set_ylim(0, 50)
ax.set_ylabel("% of one-third edits"); ax.set_title("d  Names the edited part and third"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "fig5_keypoints_only")
