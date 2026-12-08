"""Figure 5: KG-NAR recognition on State Farm (driver-disjoint folds; values from the KG-NAR release).
a: confusion matrix of the keypoint classifier (logistic regression, torso normalisation), pooled over the five test folds, row-normalised.
b: per-class F1 (mean over folds) for keypoints, frozen RGB and fusion.
c: macro-F1 under image perturbations (fold-0 models, 50 test images per class, features re-extracted)."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from common import *
from ivge_names import SF_NAMES
style()
from common import PATHS; REL = PATHS.kgnar_benchmark_results
KG = PATHS.kgnar_repo_results
P = pd.concat([pd.read_csv(REL / "predictions" / f"keypoint_all_torso_v03__fold_{k}.csv") for k in range(5)])
cm = np.zeros((10, 10)); np.add.at(cm, (P.true_class_id.to_numpy(), P.predicted_class_id.to_numpy()), 1); cmn = cm / cm.sum(1, keepdims=True)
PC = pd.read_csv(KG / "per_class_fold_metrics.csv"); RB = pd.read_csv(KG / "robustness" / "robustness_metrics.csv")
REP = [("keypoint_all_torso_v03", "keypoint", "Keypoints", "#257de0"), ("rgb_mobilenet_linear", "rgb", "Frozen RGB", "#f47230"), ("rgb_keypoint_fusion", "fusion", "Fusion", "#00b894")]
fig = plt.figure(figsize=(180 * MM, 74 * MM))
# a
ax = fig.add_axes([0.075, 0.2, 0.25, 0.66]); cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#257de0"])
ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
for (i, j), v in np.ndenumerate(cmn):
    if v >= 0.05: ax.text(j, i, f"{100*v:.0f}", ha="center", va="center", fontsize=4.6, color="white" if v > 0.55 else INK)
ax.set_xticks(range(10)); ax.set_xticklabels([f"c{k}" for k in range(10)], fontsize=5.4); ax.set_yticks(range(10)); ax.set_yticklabels([f"c{k} {SF_NAMES[k]}" for k in range(10)], fontsize=5.2)
ax.set_xlabel("predicted class", fontsize=6); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("a  Keypoint classifier, driver-disjoint (% of row)", fontsize=6.8, loc="left", x=-0.42, pad=4)
# b
ax = fig.add_axes([0.47, 0.2, 0.2, 0.66])
for k, (eid, _, lab, col) in enumerate(REP):
    f1 = PC[PC.experiment_id == eid].groupby("class_id").f1.mean().reindex(range(10)).to_numpy()
    ax.plot(f1, np.arange(10) + (k - 1) * 0.22, "o", ms=3.4, color=col, label=lab, zorder=3)
ax.set_yticks(range(10)); ax.set_yticklabels([f"c{k}" for k in range(10)], fontsize=5.4); ax.invert_yaxis(); ax.set_xlim(0.2, 1.0); ax.set_xlabel("F1 (mean over 5 folds)", fontsize=6)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", labelsize=5.6)
ax.set_title("b  Per-class F1", fontsize=6.8, loc="left", pad=4)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=5.4, frameon=False, handletextpad=0.2, columnspacing=0.8)
# c
ax = fig.add_axes([0.76, 0.2, 0.235, 0.66]); conds = [("clean", "clean"), ("dark_050", "dark\n×0.5"), ("bright_150", "bright\n×1.5"), ("face_occluded", "face\nmasked"), ("hands_occluded", "hands\nmasked")]
for k, (_, rep, lab, col) in enumerate(REP):
    v = [RB[(RB.model == rep) & (RB.condition == c)].macro_f1.iloc[0] for c, _ in conds]
    ax.bar(np.arange(5) + (k - 1) * 0.27, v, width=0.25, color=col, label=lab)
ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in conds], fontsize=5.3); ax.set_ylim(0, 0.8); ax.set_ylabel("macro-F1", fontsize=6); ax.tick_params(axis="y", labelsize=5.6)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title("c  Robustness (fold 0, 500 images)", fontsize=6.8, loc="left", pad=4)
save(fig, "fig_kgnar_recognition")
print(np.round(np.diag(cmn), 2))
