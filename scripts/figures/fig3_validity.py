"""Figure 6: is the model check valid? (a,b) planted-reliance models on State Farm: effect-only acceptance (KG-NAR masking) vs the
matched null; (c) probes: top-1 group is the known cause, by score; (d) share of groups in the 90% conformal cause set."""
import numpy as np
from common import *
style()
M = json.load(open(SRC["masking"]))
fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 58 * MM), gridspec_kw={"width_ratios": [1, 1, 2.1, 2.1], "wspace": 0.55})
def label(ax, x, v, txt, col=INK, dy=1.2):
    ax.text(x, v + dy, txt, ha="center", va="bottom", fontsize=5.8, color=col)
for ax, key, title in ((axes[0], "false_acceptance_mean", "a  False acceptance"), (axes[1], "true_acceptance_mean", "b  True acceptance")):
    for i, clf in enumerate(("logreg", "mlp")):
        for j, (kind, col) in enumerate((("effect_only", "#bdbdbd"), ("matched_null", C_INTERV))):
            v = 100 * M[f"state_farm_planted_{clf}"][kind][key]; x = i + (j - 0.5) * 0.36
            ax.bar(x, v, width=0.33, color=col, edgecolor="white", linewidth=0.6); label(ax, x, v, f"{v:.1f}")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Logistic", "MLP"]); ax.set_ylim(0, 100 if "true" in key else 32)
    ax.set_ylabel("% of claims" if "false" in key else ""); ax.set_title(title); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color="#bdbdbd", label="effect only (masking)"), Patch(color=C_INTERV, label="matched null")], frameon=False,
               loc="upper center", bbox_to_anchor=(-0.35, -0.12), ncol=1, handlelength=1, fontsize=6)
# probes: top-1 and conformal set share, both datasets
dt = pd.read_csv(SRC["dna_top1"]); dt = dt[dt.level == "group"]; st = pd.read_csv(SRC["sf_top1"])
dc = pd.read_csv(SRC["dna_conf"]); dc = dc[(dc.level == "group") & (dc.target_coverage == 0.9)]; sc = pd.read_csv(SRC["sf_conf"]); sc = sc[sc.target_coverage == 0.9]
clusters = [("Drive&Act\nlogistic", "dna", "logreg", 4), ("Drive&Act\nMLP", "dna", "mlp", 4), ("State Farm\nlogistic", "sf", "logreg", 8), ("State Farm\nMLP", "sf", "mlp", 8)]
scores = [("interv", "intervention", C_INTERV), ("attr_A", "contrastive attribution", C_CONTRAST), ("attr_pop", "population attribution", C_POP)]
for ax, what in ((axes[2], "top1"), (axes[3], "share")):
    for i, (name, ds, clf, ng) in enumerate(clusters):
        for j, (sc_, lab, col) in enumerate(scores):
            x = i + (j - 1) * 0.27
            if what == "top1":
                t = dt if ds == "dna" else st; colname = "classifier" if ds == "dna" else "classifier"
                m, lo, hi = ci(t[(t[colname] == clf) & (t.score == sc_)].top1_is_cause.iloc[0]); m, lo, hi = 100 * m, 100 * lo, 100 * hi
            else:
                if ds == "dna":
                    m = 100 * float(dc[(dc.classifier == clf) & (dc.score == sc_)].mean_set_size.iloc[0]) / ng; lo = hi = None
                else:
                    mm, l_, h_ = ci(sc[(sc.classifier == clf) & (sc.score == sc_)].mean_set_size.iloc[0]); m, lo, hi = 100 * mm / ng, 100 * l_ / ng, 100 * h_ / ng
            ax.bar(x, m, width=0.25, color=col, edgecolor="white", linewidth=0.6, label=lab if i == 0 else None)
            if lo is not None: ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
        if what == "top1": ax.plot([i - 0.42, i + 0.42], [100 / ng] * 2, color=INK2, lw=0.6, ls=(0, (2, 1.5)))
    ax.set_xticks(range(4)); ax.set_xticklabels(["Logistic", "MLP", "Logistic", "MLP"], fontsize=6); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for xc, ds in ((0.5, "Drive&Act"), (2.5, "State Farm")):
        ax.text(xc, -0.13, ds, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, fontweight="bold", color=INK)
    ax.axvline(1.5, color=GRID, lw=0.8)
axes[2].set_ylim(0, 85); axes[2].set_ylabel("% of flipped probes"); axes[2].set_title("c  Known cause ranked first")
axes[3].set_ylim(0, 85); axes[3].set_ylabel("% of groups in the set"); axes[3].set_title("d  90% conformal set size")
axes[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.15, -0.24), ncol=3, handlelength=1, fontsize=6)
save(fig, "fig3_validity")
