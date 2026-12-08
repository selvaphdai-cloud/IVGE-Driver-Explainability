"""Figure 4: keypoints and recognition, skeletons only (no camera images).
a: State Farm, one correctly classified test image per class (2D MediaPipe body, face and hand keypoints; driver-disjoint folds, logistic).
b: Drive&Act, six correctly classified test clips (3D upper-body pose, front view; start and end frames faint).
c: State Farm stage-1 evidence by class: mean Shapley contribution of each body-part group to the predicted-vs-runner-up margin.
d: participant leakage: macro-F1 under driver-disjoint vs random image splits (KG-NAR release, 5 folds, 95% CI)."""
import glob, json, sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from common import *
sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.state_farm import CLASS_NAMES
from ivge.pose_edit import ASPECT
style()
from ivge.paths import PATHS; F = PATHS.state_farm_features
body = np.load(F / "body.npy", mmap_mode="r"); face = np.load(F / "face.npy", mmap_mode="r"); hands = np.load(F / "hands.npy", mmap_mode="r")
P_HEAD, P_RA, P_LA, P_TOR = "#6a4ce2", "#00b894", "#f2a600", "#8c8c8c"
BI = {k: i for i, k in enumerate((0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))}
POSE_EDGES = [((11, 12), P_TOR), ((12, 14), P_RA), ((14, 16), P_RA), ((16, 18), P_RA), ((16, 20), P_RA), ((16, 22), P_RA), ((18, 20), P_RA),
              ((11, 13), P_LA), ((13, 15), P_LA), ((15, 17), P_LA), ((15, 19), P_LA), ((15, 21), P_LA), ((17, 19), P_LA), ((9, 10), P_HEAD), ((7, 0), P_HEAD), ((8, 0), P_HEAD)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
VIS = 0.3
def sf_xy(i):
    b = np.array(body[i])
    T = lambda a: a[..., :2] * np.array([ASPECT, -1.0])   # image space, aspect-corrected, y up
    return b, T
def draw_sf(ax, i):
    b, T = sf_xy(i); pts = T(b); vis = b[:, 3] >= VIS
    for (a_, b_), c in POSE_EDGES:
        if vis[BI[a_]] and vis[BI[b_]]:
            ax.plot(*zip(pts[BI[a_]], pts[BI[b_]]), color=c, lw=1.3 if c != P_HEAD else 0.8, solid_capstyle="round", zorder=2)
    for k in (0, 7, 8):
        if vis[BI[k]]: ax.plot(*pts[BI[k]], "o", ms=1.8, color=P_HEAD, zorder=3)
    fc = np.array(face[i])
    if np.isfinite(fc[:, 0]).all(): ax.plot(*T(fc).T, ".", ms=1.2, color=P_HEAD, alpha=0.7, zorder=2)
    for h in (0, 1):
        hh = np.array(hands[i, h])
        if not np.isfinite(hh[:, 0]).all(): continue
        hp = T(hh); c = (P_LA, P_RA)[h]   # MediaPipe handedness label (index 0 'left', 1 'right'), as in the evidence groups
        for a_, b_ in HAND_EDGES: ax.plot(*zip(hp[a_], hp[b_]), color=c, lw=0.6, zorder=2)
    return pts
# ---- State Farm evidence (5 folds, logistic, population-reference Shapley)
EV = []
for f in sorted(glob.glob(str(RES / "*evidence_fold*_logreg_v3" / "evidence.jsonl"))):
    EV += [json.loads(l) for l in open(f)]
print("SF evidence records", len(EV))
picks, used = {}, set()
for c in range(10):
    cand = sorted([r for r in EV if r["true_class"] == c and r["prediction"]["class_id"] == c and r["detection"]["pose_detected"]], key=lambda r: -r["prediction"]["probability"])
    cand = [r for r in cand if body[r["sample_index"], BI[11], 3] >= VIS and body[r["sample_index"], BI[12], 3] >= VIS]
    pick = next((r for r in cand if r["driver"] not in used), cand[0]); used.add(pick["driver"]); picks[c] = pick
GROUPS = ["head_pose_points", "face_mesh", "right_arm", "right_hand_landmarks", "left_arm", "left_hand_landmarks", "shoulders", "image_quality_flags"]
GLAB = ["head points", "face mesh", "right arm", "right hand", "left arm", "left hand", "shoulders", "quality flags"]
M = np.zeros((10, 8)); N = np.zeros(10, int)
for r in EV:
    c = r["prediction"]["class_id"]
    if r["true_class"] != c: continue
    gm = {g["group"]: g["contribution_to_prediction_vs_runner_up"] + g["contribution_from_missing_detections"] for g in r["groups"]}
    M[c] += [gm[g] for g in GROUPS]; N[c] += 1
M /= N[:, None]
# ---- Drive&Act picks (MLP, test participants, correct and confident)
d = dna.load(with_seq=True); J = {j: i for i, j in enumerate(dna.JOINTS)}
DNA_PICKS = [868, 2899, 7061, 849, 9775, 2689]
DEV = {}
for f in sorted(glob.glob(str(RES / "*dna_evidence_split*_mlp" / "evidence.jsonl"))):
    for l in open(f):
        r = json.loads(l)
        if r.get("sample_index") in DNA_PICKS and "probe_id" not in r: DEV[r["sample_index"]] = r
DEDGES = [(("nose", "rEye"), P_HEAD), (("nose", "lEye"), P_HEAD), (("rEye", "rEar"), P_HEAD), (("neck", "nose"), P_HEAD), (("neck", "rShoulder"), P_TOR), (("neck", "lShoulder"), P_TOR),
          (("rShoulder", "rElbow"), P_RA), (("rElbow", "rWrist"), P_RA), (("lShoulder", "lElbow"), P_LA), (("lElbow", "lWrist"), P_LA), (("neck", "midHip"), P_TOR), (("midHip", "rHip"), P_TOR), (("midHip", "lHip"), P_TOR)]
# ---- leakage (KG-NAR release summary)
S = pd.read_csv(PATHS.kgnar_benchmark_results / "experiment_summary.csv").set_index("experiment_id")
LEAK = [("Keypoints (logistic)", "keypoint_all_torso_v03", "random_image_keypoint"), ("RGB (frozen MobileNet, linear)", "rgb_mobilenet_linear", "random_image_rgb"),
        ("RGB + keypoints (fusion)", "rgb_keypoint_fusion", "random_image_fusion")]
# ================= figure
fig = plt.figure(figsize=(180 * MM, 190 * MM))
fig.text(0.005, 0.993, "a", fontsize=10, fontweight="bold", va="top")
fig.text(0.03, 0.991, "State Farm: 2D body, face and hand keypoints (MediaPipe, image coordinates), one correctly classified test image per class", fontsize=7, fontweight="bold", va="top")
pts_all = []
for p_ in picks.values():
    i = p_["sample_index"]; b_, T_ = sf_xy(i); pts_all.append(T_(b_)[b_[:, 3] >= VIS])
    for h in (0, 1):
        hh = np.array(hands[i, h])
        if np.isfinite(hh[:, 0]).all(): pts_all.append(T_(hh))
allp = np.concatenate(pts_all)
xl = (max(np.percentile(allp[:, 0], 0.5) - 0.06, 0), min(np.percentile(allp[:, 0], 99.5) + 0.06, ASPECT)); yl = (max(np.percentile(allp[:, 1], 0.5) - 0.06, -1), min(np.percentile(allp[:, 1], 99.5) + 0.06, 0))
leg = [Line2D([], [], color=P_HEAD, lw=1.5, label="head and face"), Line2D([], [], color=P_RA, lw=1.5, label="right arm and hand"),
       Line2D([], [], color=P_LA, lw=1.5, label="left arm and hand"), Line2D([], [], color=P_TOR, lw=1.5, label="shoulders / torso")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.025, 0.975), ncol=4, fontsize=5.8, frameon=False, handlelength=1.6, columnspacing=1.2)
tw = 0.188; th = tw * 180 / 190 * (yl[1] - yl[0]) / (xl[1] - xl[0])
for c in range(10):
    rr, cc = divmod(c, 5); x0 = 0.02 + cc * (tw + 0.008); y0 = 0.935 - (rr + 1) * th - rr * 0.04
    ax = fig.add_axes([x0, y0, tw, th]); draw_sf(ax, picks[c]["sample_index"])
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GRID)
    ax.set_title(f"c{c} {CLASS_NAMES[c]}", fontsize=6.3, pad=2)
    ax.text(0.5, -0.03, f"predicted correctly, p = {picks[c]['prediction']['probability']:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=5.4, color=INK2)
A_BOTTOM = 0.935 - 2 * th - 0.04 - 0.03
# b
yb = A_BOTTOM - 0.035
fig.text(0.005, yb + 0.03, "b", fontsize=10, fontweight="bold", va="top")
fig.text(0.03, yb + 0.028, "Drive&Act: 3D upper-body pose (front view), correctly classified test clips; middle frame solid, start and end frames faint", fontsize=7, fontweight="bold", va="top")
allxy = np.concatenate([d.seq[i][:, :, [0, 1]].reshape(-1, 2) for i in DNA_PICKS]); allxy = allxy[np.isfinite(allxy).all(1)]
dxl = (np.percentile(allxy[:, 0], 0.5) - 0.12, np.percentile(allxy[:, 0], 99.5) + 0.12); dyl = (np.percentile(allxy[:, 1], 0.5) - 0.12, np.percentile(allxy[:, 1], 99.5) + 0.12)
dw = 0.155
for k, i in enumerate(DNA_PICKS):
    ax = fig.add_axes([0.02 + k * (dw + 0.008), yb - 0.205, dw, 0.18]); Sq = d.seq[i]
    for f, alpha, lw in ((3, 0.25, 0.9), (26, 0.25, 0.9), (15, 1.0, 1.5)):
        for (a_, b_), c in DEDGES:
            pa, pb = Sq[f, J[a_]], Sq[f, J[b_]]
            if np.isfinite(pa).all() and np.isfinite(pb).all(): ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=c, lw=lw, alpha=alpha, solid_capstyle="round")
    ax.set_xlim(*dxl); ax.set_ylim(*dyl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GRID)
    r = DEV[i]; ax.set_title(r["prediction"]["name"], fontsize=6.3, pad=2)
    ax.text(0.5, -0.03, f"predicted correctly, p = {r['prediction']['probability']:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=5.4, color=INK2)
# c heatmap
YC = yb - 0.25
fig.text(0.005, YC, "c", fontsize=10, fontweight="bold", va="top")
fig.text(0.03, YC - 0.002, "Stage-1 evidence by class (State Farm, logistic)", fontsize=7, fontweight="bold", va="top")
ax = fig.add_axes([0.16, YC - 0.255, 0.40, 0.19])
CMAP = LinearSegmentedColormap.from_list("div", [C_GEMMA, "#f2f2f2", C_QWEN]); vm = np.abs(M).max()
ax.imshow(M, cmap=CMAP, vmin=-vm, vmax=vm, aspect="auto")
for (ii, jj), v in np.ndenumerate(M): ax.text(jj, ii, f"{v:+.1f}", ha="center", va="center", fontsize=5.2, color=INK)
ax.set_yticks(range(10)); ax.set_yticklabels([f"c{c} {CLASS_NAMES[c]}" for c in range(10)], fontsize=5.8)
ax.set_xticks(range(8)); ax.set_xticklabels(GLAB, fontsize=5.6, rotation=35, ha="right"); ax.xaxis.tick_top(); ax.tick_params(length=0)
for t in ax.get_xticklabels(): t.set_ha("left")
[s.set_visible(False) for s in ax.spines.values()]
ax.text(-0.33, -0.035, "Mean Shapley value (log-odds) toward the predicted class vs the runner-up; blue favours the prediction, orange the runner-up.\n"
        f"Correctly classified test images, n = {N.sum()} (5 driver-disjoint folds); population-median reference; includes missing-detection indicators.",
        transform=ax.transAxes, fontsize=5.2, color=INK2, va="top")
# d dumbbell
fig.text(0.62, YC, "d", fontsize=10, fontweight="bold", va="top")
fig.text(0.645, YC - 0.002, "Participant leakage (State Farm, macro-F1)", fontsize=7, fontweight="bold", va="top")
ax = fig.add_axes([0.645, YC - 0.23, 0.335, 0.19])
for k, (lab, dis, rnd) in enumerate(LEAK):
    y = 2 - k; a_, b_ = S.loc[dis], S.loc[rnd]
    ax.plot([a_.macro_f1_mean, b_.macro_f1_mean], [y, y], color=GRID, lw=2.2, zorder=1)
    for row, mk in ((a_, "o"), (b_, "o")):
        ax.errorbar(row.macro_f1_mean, y, xerr=[[row.macro_f1_mean - row.macro_f1_ci95_low], [row.macro_f1_ci95_high - row.macro_f1_mean]], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=2)
    ax.plot(a_.macro_f1_mean, y, "o", ms=5, color=INK, zorder=3); ax.plot(b_.macro_f1_mean, y, "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=3)
    ax.text(a_.macro_f1_mean, y - 0.2, f"{a_.macro_f1_mean:.3f}", ha="center", va="top", fontsize=5.6, color=INK)
    ax.text(b_.macro_f1_mean, y - 0.2, f"{b_.macro_f1_mean:.3f}", ha="center", va="top", fontsize=5.6, color=INK)
    ax.text(0.465, y + 0.3, lab, ha="left", va="bottom", fontsize=5.9, color=INK)
ax.set_xlim(0.46, 1.0); ax.set_ylim(-0.7, 2.75); ax.set_yticks([]); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.tick_params(labelsize=5.8)
for s in ("left", "right", "top"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, ms=4.5, label="driver-disjoint folds"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.5, label="random image split (leaky)")],
          loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=5.6, frameon=False, handletextpad=0.3)
save(fig, "stage1_keypoints")
print({c: (p["sample_index"], p["driver"]) for c, p in picks.items()}); print(N)
