"""Figure 7: LLM explanations with model evidence on Drive&Act (1,200 items per source; 95% CIs by participant bootstrap)."""
import numpy as np
from common import *
style()
T = pd.read_csv(SRC["dna_llm"]).set_index("tag")
SRCS = [("qwen3.6_latest_pd1", "qwen3.6", C_QWEN), ("gemma4_12b_pd1", "gemma4", C_GEMMA), ("template_top3", "template", C_TEMPLATE)]
fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 56 * MM), gridspec_kw={"width_ratios": [1, 1, 2.2, 1.6], "wspace": 0.6})
def dots(ax, col, title, xlab, lim):
    for k, (tag, name, c) in enumerate(SRCS):
        m, lo, hi = ci(T.loc[tag, col]); m, lo, hi = 100 * m, 100 * lo, 100 * hi
        ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=c, ecolor=c, elinewidth=1, capsize=1.5)
        ax.text(hi + (lim[1] - lim[0]) * 0.06, k, f"{m:.1f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([s[1] for s in SRCS]); ax.set_ylim(2.6, -0.6); ax.set_xlim(*lim)
    ax.set_title(title); ax.set_xlabel(xlab); ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
dots(axes[0], "items_fully_correct", "a  Narration", "% items with no error", (97, 100.6))
dots(axes[1], "mlp_correct_claims_failing_intervention", "b  Fails model check", "% correctly narrated\nMLP claims", (0, 9))
axes[1].set_yticklabels([])
ax = axes[2]; metrics = [("probe_first_claim_group_is_cause", "first\nclaim"), ("probe_names_cause_group", "any\nclaim"), ("probe_conformal90_names_cause", "any claim,\nconformal 90%")]
for i, (col, lab) in enumerate(metrics):
    for k, (tag, name, c) in enumerate(SRCS):
        m, lo, hi = ci(T.loc[tag, col]); m, lo, hi = 100 * m, 100 * lo, 100 * hi; x = i + (k - 1) * 0.26
        ax.bar(x, m, width=0.24, color=c, edgecolor="white", linewidth=0.6, label=name if i == 0 else None)
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
ax.set_xticks(range(3)); ax.set_xticklabels([m[1] for m in metrics], fontsize=6); ax.set_ylim(0, 100); ax.set_ylabel("% of flipped probes")
ax.set_title("c  Names the known cause"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", fontsize=6, handlelength=1, ncol=3, bbox_to_anchor=(0.5, -0.2))
ax = axes[3]; stages = ["none", "90%", "80%"]
for k, (tag, name, c) in enumerate(SRCS):
    v = [100 * float(z) for z in T.loc[tag, "probe_precision_all/conf90/conf80"].split("/")]; xs = np.arange(3) + (k - 1) * 0.06
    ax.plot(xs, v, "-o", color=c, ms=3.2, lw=1.2)
    if k == 0:
        for xx, vv in zip(xs, v): ax.text(xx - 0.12, vv + 1.5, f"{vv:.0f}", fontsize=5.8, ha="right", color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(stages, fontsize=6); ax.set_ylim(20, 65); ax.set_xlim(-0.4, 2.3)
ax.set_ylabel("% of claims naming the cause"); ax.set_xlabel("conformal filter"); ax.set_title("d  Precision"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "fig4_llm")
