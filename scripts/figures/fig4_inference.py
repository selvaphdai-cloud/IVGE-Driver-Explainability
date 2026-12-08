"""Figures 8-10: inference from input to verified explanation (Drive&Act clips, a Drive&Act probe, State Farm).
Page 1 (rows a-c): Drive&Act real test clips with the raw Kinect colour frames (faces retained, authors' decision 5 Dec 2026).
Page 2 (rows d-f): Drive&Act known-cause probe (skeleton only: the transplanted arm has no camera frame) and two State Farm rows
(skeletons only: competition rules). All numbers are read from existing evidence, verified claims and the movement check."""
import glob, json, sys, textwrap
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from common import *
sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.paths import PATHS, pointer, pointers
from ivge.state_farm import CLASS_NAMES as SFN
from ivge.pose_edit import ASPECT, class_targets, move_arm
style()
C_BAD = "#c0392b"; GRAY = "#9e9e9e"; C_D0T = "#b07d00"
CMAP = LinearSegmentedColormap.from_list("div", [C_GEMMA, "#f2f2f2", C_QWEN])
def tier_col(t): return C_INTERV if t in ("key", "supported") else C_BAD if t == "contradicted" else INK2
# ---------------- Drive&Act
d = dna.load(with_seq=True); J = {j: i for i, j in enumerate(dna.JOINTS)}; DCL = [dna.pretty(c) for c in d.classes]
EDGES = [("nose", "rEye"), ("nose", "lEye"), ("rEye", "rEar"), ("neck", "nose"), ("neck", "rShoulder"), ("neck", "lShoulder"), ("rShoulder", "rElbow"),
         ("rElbow", "rWrist"), ("lShoulder", "lElbow"), ("lElbow", "lWrist"), ("neck", "midHip"), ("midHip", "rHip"), ("midHip", "lHip")]
PART_EDGES = {"right_arm": {("rShoulder", "rElbow"), ("rElbow", "rWrist")}, "left_arm": {("lShoulder", "lElbow"), ("lElbow", "lWrist")},
              "head": {("nose", "rEye"), ("nose", "lEye"), ("rEye", "rEar"), ("neck", "nose")}, "torso": {("neck", "rShoulder"), ("neck", "lShoulder"), ("neck", "midHip"), ("midHip", "rHip"), ("midHip", "lHip")}}
FR = pointer("current_dna_kinect_frames"); FRM = pd.read_csv(FR / "frames.csv")
MV = pd.read_csv(pointer("current_dna_movement_check") / "statements.csv"); MV = MV[MV.check == "B_text"]
def movement(tag, sset, split, clf, key, claim_no):
    m = MV[(MV.tag == tag) & (MV.set == sset) & (MV.split == split) & (MV.clf == clf) & (MV.key.astype(str) == str(key)) & (MV.claim_no == claim_no)]
    if not len(m): return "–"
    nm = lambda p: p.replace("_", " ")
    parts = [f"{nm(p)} contradicted" for p, v in zip(m.predicate, m.verdict) if v == "contradicted"]
    parts += [f"{nm(p)} borderline" for p, v in zip(m.predicate, m.verdict) if v == "borderline"]
    sup = [nm(p) for p, v in zip(m.predicate, m.verdict) if v == "supported"]
    if len(sup) == 1: parts.append(f"{sup[0]} supported")
    elif len(sup) > 1: parts.append(f"{len(sup)} statements supported")
    return "; ".join(parts)
def dclaims(dirpath, tag, key):
    q = sorted(glob.glob(str(dirpath / f"{tag}_verified_[0-9]*")))[-1]; c = pd.read_csv(q + "/claims.csv"); return c[c.key.astype(str) == str(key)].sort_values("claim_no")
def dev(path, key, field): return next(r for r in map(json.loads, open(path)) if str(r[field]) == str(key))
EDIR = {(s, c): Path(sorted(glob.glob(str(RES / f"*_dna_evidence_split{s}_{c}")))[-1]) for s in (0, 1, 2) for c in ("logreg", "mlp")}
def probe_seq(probes_csv, pid):
    r = pd.read_csv(probes_csv).set_index("probe_id").loc[pid]; S0 = d.seq[int(r.sample_index)]; D_ = d.seq[int(r.donor_index)]; S = S0.copy()
    frames = np.arange(30) if r.edit_window == "whole" else np.array_split(np.arange(30), 3)[dna.WINDOWS.index(r.edit_window)]
    for j in dna.GROUP_JOINTS[r.edit_group]:
        if not np.isfinite(D_[:, J[j]]).all(): continue
        anchor = {"right_arm": "rShoulder", "left_arm": "lShoulder", "head": "neck"}[r.edit_group]
        S[frames, J[j]] = D_[frames, J[j]] if r.edit_group == "head" else S0[frames, J[anchor]] + (D_[frames, J[j]] - D_[frames, J[anchor]])
    return S, r
# ---------------- State Farm
F = PATHS.state_farm_features
sbody = np.load(F / "body.npy"); sface = np.load(F / "face.npy", mmap_mode="r"); shands = np.load(F / "hands.npy")
SY = pd.read_csv(F / "metadata.csv", dtype=str, keep_default_na=False).class_label.str[1:].astype(int).to_numpy()
SFOLD = pd.read_csv(PATHS.state_farm_folds).fold.to_numpy()
BI = {k: i for i, k in enumerate((0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))}
GE = {"shoulders": [(11, 12)], "right_arm": [(12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20)], "left_arm": [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19)],
      "head_pose_points": [(9, 10), (7, 0), (8, 0)]}
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
HAND_OF = {"left_hand_landmarks": 0, "right_hand_landmarks": 1}
SGROUPS = ["head_pose_points", "face_mesh", "right_arm", "right_hand_landmarks", "left_arm", "left_hand_landmarks", "shoulders", "image_quality_flags"]
SGL = {"head_pose_points": "head points", "face_mesh": "face mesh", "right_arm": "right arm", "right_hand_landmarks": "right hand", "left_arm": "left arm",
       "left_hand_landmarks": "left hand", "shoulders": "shoulders", "image_quality_flags": "quality flags"}
T2 = lambda a: np.asarray(a)[..., :2] * np.array([ASPECT, -1.0])
SCL = pd.read_csv(pointer("current_llm_allfolds") / "claims.csv"); SCL = SCL[SCL.model == "qwen3.6_latest"]
def sclaims(src_prefix, key):
    c = SCL[(SCL.source.str.startswith(src_prefix)) & (SCL.key == key)]; return c.sort_values("claim_no")
# ---------------- drawing helpers
def pose_tile(ax, S, f, hi, xl, yl):
    for a, b in EDGES:
        pa, pb = S[f, J[a]], S[f, J[b]]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()): continue
        col, lw = GRAY, 1.1
        for g, c in hi.items():
            if (a, b) in PART_EDGES.get(g, ()): col, lw = c, 1.8
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=col, lw=lw, solid_capstyle="round")
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GRID)
def heat(fig, rect, ev):
    ax = fig.add_axes(rect); G = ["head", "torso", "right_arm", "left_arm"]; gm = {g["group"]: g for g in ev["groups"]}
    V = np.array([[gm[g]["contribution_by_window"][w] for w in dna.WINDOWS] for g in G]); vm = max(np.abs(V).max(), 1e-6)
    ax.imshow(V, cmap=CMAP, vmin=-vm, vmax=vm, aspect="auto")
    for (ii, jj), v in np.ndenumerate(V): ax.text(jj, ii, f"{v:+.1f}", ha="center", va="center", fontsize=4.8, color=INK)
    ax.set_yticks(range(4)); ax.set_yticklabels(["head", "torso", "right arm", "left arm"], fontsize=5.4); ax.set_xticks(range(3)); ax.set_xticklabels(["start", "mid", "end"], fontsize=5.2)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title("Evidence the\nLLM saw\n(log-odds)", fontsize=5.6, loc="left", pad=2, fontweight="bold")
    ax.text(0.0, -0.13, "blue: toward prediction\norange: toward runner-up", transform=ax.transAxes, fontsize=4.9, color=INK2, va="top")
def bars(fig, rect, ev):
    ax = fig.add_axes(rect); gm = {g["group"]: g for g in ev["groups"]}
    V = np.array([gm[g]["contribution_to_prediction_vs_runner_up"] + gm[g]["contribution_from_missing_detections"] for g in SGROUPS])
    ax.barh(range(8), V, color=[C_QWEN if v >= 0 else C_GEMMA for v in V], height=0.65); ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(8)); ax.set_yticklabels([SGL[g] for g in SGROUPS], fontsize=5.3); ax.invert_yaxis(); ax.tick_params(axis="x", labelsize=5.0, length=2); ax.tick_params(axis="y", length=0)
    vm = np.abs(V).max() * 1.6; ax.set_xlim(-vm, vm)
    for k, v in enumerate(V): ax.text(v + (0.05 if v >= 0 else -0.05) * vm, k, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=4.8, color=INK)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("Evidence the\nLLM saw\n(log-odds)", fontsize=5.6, loc="left", pad=2, fontweight="bold")
    ax.text(0.0, -0.13, "blue: toward prediction\norange: toward runner-up", transform=ax.transAxes, fontsize=4.9, color=INK2, va="top")
class Card:
    XN, XM, XV = 0.565, 0.645, 0.818
    def __init__(s, fig, rect, movement_col=True): s.ax = fig.add_axes(rect); s.ax.axis("off"); s.ax.set_xlim(0, 1); s.ax.set_ylim(0, 1); s.y = 0.985; s.mv = movement_col
    def header(s, txt, col):
        a = s.ax; a.text(0, s.y, txt, fontsize=5.9, fontweight="bold", color=col, va="top")
        a.text(s.XN, s.y, "narration", fontsize=5.0, color=INK2, va="top"); a.text(s.XM, s.y, "model check", fontsize=5.0, color=INK2, va="top")
        if s.mv: a.text(s.XV, s.y, "movement", fontsize=5.0, color=INK2, va="top")
        s.y -= 0.058
    def line(s, no, text, narr, tier, effect, mv=None):
        lines = textwrap.wrap(f"{no}. “{text}”", 56)
        if len(lines) > 2: lines = lines[:2]; lines[1] = lines[1][:52].rstrip(" ,.") + "…”"
        eff = "" if effect is None or not np.isfinite(effect) else f" {effect:+.1f}"
        a = s.ax; a.text(0, s.y, "\n".join(lines), fontsize=5.3, va="top", color=INK, linespacing=1.12)
        a.text(s.XN, s.y, narr, fontsize=5.3, va="top", color=INK); a.text(s.XM, s.y, f"{tier}{eff}", fontsize=5.3, va="top", color=tier_col(tier))
        nmv = 1
        if s.mv and mv is not None:
            w = textwrap.wrap(mv, 23); nmv = len(w); a.text(s.XV, s.y, "\n".join(w), fontsize=4.9, va="top", color=INK2, linespacing=1.08)
        s.y -= 0.037 * max(len(lines), nmv) + 0.016
    def gap(s, v=0.02): s.y -= v
def narr_of(c, d0=False):
    if d0: return "n/a"
    e = getattr(c, "error_type", None) if hasattr(c, "error_type") else None
    if hasattr(c, "narration") and isinstance(getattr(c, "narration"), str): return "ok" if c.narration == "consistent" else c.narration
    return "ok" if not isinstance(e, str) or not e else e.split("_")[0]
def hi_from(c1, groups_ok=None):
    hi = {}
    if c1.tier.iloc[0] in ("key", "supported"): hi[c1.group.iloc[0]] = C_QWEN
    for g in c1[c1.tier == "contradicted"].group: hi[g] = C_BAD
    return hi
def title(fig, top, tag, txt):
    fig.text(0.004, top, tag, fontsize=9.5, fontweight="bold", va="top"); fig.text(0.026, top - 0.002, txt, fontsize=6.0, va="top", fontweight="bold")
def dna_card(fig, rect, c1, c0, sset, split, clf, key):
    cd = Card(fig, rect); cd.header("LLM with model evidence (qwen3.6)", C_QWEN)
    for c in c1.itertuples(): cd.line(int(c.claim_no) + 1, c.text, narr_of(c), c.tier, c.effect, movement("qwen3.6_latest_pd1", sset, split, clf, key, int(c.claim_no)))
    cd.gap(); cd.header("Same LLM, keypoints only (no model evidence)", C_D0T)
    for c in c0.itertuples(): cd.line(int(c.claim_no) + 1, c.text, "n/a", c.tier, c.effect, movement("qwen3.6_latest_pd0", sset, split, clf, key, int(c.claim_no)))
    if cd.y < 0: print("WARNING card overflow", key, round(cd.y, 3))
CLFN = {"logreg": "logistic regression", "mlp": "perceptron"}
W_IN, H_IN = 180 * MM, 205 * MM; HROW = 0.325; TOPS = [0.988, 0.663, 0.338]
TW = 0.098; TH = TW * (W_IN / H_IN) * 0.75; X0 = 0.006; XH = 0.372; XC = 0.47
def dna_limits(seqs):
    a = np.concatenate([s[:, :, [0, 1]].reshape(-1, 2) for s in seqs]); a = a[np.isfinite(a).all(1)]
    return (np.percentile(a[:, 0], 0.5) - 0.1, np.percentile(a[:, 0], 99.5) + 0.1), (np.percentile(a[:, 1], 0.5) - 0.1, np.percentile(a[:, 1], 99.5) + 0.1)
# ================= page 1 (and Supplementary Fig. S1, same layout)
P1 = [("a", 6152, 2, "mlp", "Talking on phone: all claims pass"), ("b", 2782, 0, "mlp", "Putting on jacket: a correctly narrated claim is contradicted by the model"),
      ("c", 1624, 0, "logreg", "Taking off jacket, misclassified: the explanation shows the error")]
S1 = [("a", 7537, 0, "logreg", "Drinking: all claims pass, two about the middle third"), ("b", 7329, 0, "logreg", "Fastening seat belt: all claims pass"),
      ("c", 1334, 1, "mlp", "Using multimedia display: one claim contradicted, one negligible")]
def dna_page(spec, name):
    fig = plt.figure(figsize=(W_IN, H_IN)); xl, yl = dna_limits([d.seq[k] for _, k, *_ in spec])
    for (tag, key, split, clf, kind), top in zip(spec, TOPS):
        ed = EDIR[(split, clf)]; ev = dev(ed / "evidence.jsonl", key, "sample_index"); pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]
        c1 = dclaims(ed / "llm", "qwen3.6_latest_pd1", key); c0 = dclaims(ed / "llm", "qwen3.6_latest_pd0", key); hi = hi_from(c1)
        title(fig, top, tag, f"{kind}.  Annotated: {DCL[ev['true_class']]}.  Predicted: {pn} (p = {ev['prediction']['probability']:.2f}); runner-up: {rn}.  "
              f"Participant {ev['participant']}, {CLFN[clf]}.")
        for j, (kf, f) in enumerate((("start", 3), ("middle", 15), ("end", 26))):
            x = X0 + j * (TW + 0.006); fr = FRM[(FRM.sample_index == key) & (FRM.keyframe == kf)].iloc[0]
            ax = fig.add_axes([x, top - 0.03 - TH, TW, TH]); ax.imshow(Image.open(FR / fr.file).crop((0, 0, 720, 540))); ax.axis("off")
            ax.set_title(kf, fontsize=5.3, color=INK2, pad=1.2)
            ax = fig.add_axes([x, top - 0.036 - 2 * TH, TW, TH]); pose_tile(ax, d.seq[key], f, hi, xl, yl)
        fig.text(X0, top - 0.042 - 2 * TH, "Top: Kinect colour frames (not seen by the model).\nBottom: the classifier's input, 3D pose (front view).", fontsize=5.0, color=INK2, va="top")
        heat(fig, [XH, top - HROW + 0.07, 0.086, HROW - 0.14], ev)
        dna_card(fig, [XC, top - HROW + 0.006, 1 - XC, HROW - 0.03], c1, c0, "real", split, clf, key)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
dna_page(P1, "fig4_inference_p1"); dna_page(S1, "figS1_inference_dna")
# ================= page 2
fig = plt.figure(figsize=(W_IN, H_IN))
# d: Drive&Act probe 9451
E0 = EDIR[(0, "mlp")]; S9, r9 = probe_seq(next(p for p in pointers("current_dna_probes") if p.name.endswith("split0_mlp")) / "probes.csv", 9451)
ev = dev(E0 / "probes" / "probe_evidence.jsonl", 9451, "probe_id"); pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]
c1 = dclaims(E0 / "probes" / "llm", "qwen3.6_latest_pd1", 9451); c0 = dclaims(E0 / "probes" / "llm", "qwen3.6_latest_pd0", 9451)
hi = {"right_arm": C_QWEN, "torso": C_BAD}; top = TOPS[0]; xl, yl = dna_limits([S9])
title(fig, top, "a", f"Drive&Act probe: right-arm trajectory of a placing-an-object clip transplanted.  Annotated: {DCL[int(r9.true_class)]}.  Predicted: {pn} (p = {ev['prediction']['probability']:.2f}); runner-up: {rn}.")
for j, (kf, f) in enumerate((("start", 3), ("middle", 15), ("end", 26))):
    x = X0 + j * (TW + 0.006); ax = fig.add_axes([x, top - 0.033 - 1.6 * TH, TW, 1.6 * TH]); pose_tile(ax, S9, f, hi, xl, yl); ax.set_title(kf, fontsize=5.3, color=INK2, pad=1.2)
fig.text(X0, top - 0.04 - 1.6 * TH, "The classifier's input after the edit, 3D pose (front view).\nNo camera frame exists for the transplanted arm.", fontsize=5.0, color=INK2, va="top")
heat(fig, [XH, top - HROW + 0.07, 0.086, HROW - 0.14], ev)
dna_card(fig, [XC, top - HROW + 0.006, 1 - XC, HROW - 0.03], c1, c0, "probes", 0, "mlp", 9451)
# e, f: State Farm
_rel = lambda q: q.relative_to(ROOT).as_posix()
SF = [("b", "real", _rel(pointer("current_evidence_mlp_v3")) + "/llm/qwen3.6_latest_p3_verified", 16200, 0, "perceptron", "State Farm test image: a correctly narrated claim is contradicted"),
      ("c", "probes", _rel(pointer("current_probes_out")) + "/evidence_v3/llm/qwen3.6_latest_p3_verified", 1347, 0, "logistic regression", "State Farm probe (inverse kinematics)")]
for (tag, sset, src, key, fold, clfn, kind), top in zip(SF, TOPS[1:]):
    c = sclaims(src, key); sd = ROOT / src.rsplit("/llm/", 1)[0]
    if sset == "real":
        ev = dev(sd / "evidence.jsonl", key, "sample_index"); i = ev["sample_index"]; b, h, f_ = sbody[i], shands[i], sface[i]; ghost = None
        extra = f"Annotated: {SFN[ev['true_class']]}."
    else:
        ev = dev(sd / "probe_evidence.jsonl", key, "probe_id"); pr = pd.read_csv(sd.parent / "probes.csv").set_index("probe_id").loc[key]; i = int(pr.sample_index)
        tg = class_targets(sbody, SY, np.flatnonzero(SFOLD != fold)); side = pr.edit.split("_")[1]
        b, h, _ = move_arm(sbody[i], shands[i], side, tg[int(pr.target_class)]); f_ = sface[i]; ghost = sbody[i]
        extra = f"Right arm moved toward {SFN[int(pr.target_class)]}; annotated: {SFN[SY[i]]}."
    pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]
    hi = {}
    if c.tier.iloc[0] in ("key", "supported"): hi[c.group.iloc[0]] = C_QWEN
    for g in c[c.tier == "contradicted"].group: hi[g] = C_BAD
    title(fig, top, tag, f"{kind}.  {extra}  Predicted: {pn} (p = {ev['prediction']['probability']:.2f}); runner-up: {rn}.  {clfn.capitalize()}.")
    ax = fig.add_axes([X0, top - HROW + 0.045, 3 * TW + 0.012, HROW - 0.08]); vis = b[:, 3] >= 0.3; P = T2(b)
    if ghost is not None:
        G = T2(ghost)
        for a_, b_ in GE["right_arm" if side == "right" else "left_arm"]:
            if vis[BI[a_]] and vis[BI[b_]]: ax.plot(*zip(G[BI[a_]], G[BI[b_]]), color="#c8c8c8", lw=1.0, ls=(0, (2, 1.5)))
    for g, edges in GE.items():
        for a_, b_ in edges:
            if vis[BI[a_]] and vis[BI[b_]]: ax.plot(*zip(P[BI[a_]], P[BI[b_]]), color=hi.get(g, GRAY), lw=1.8 if g in hi else 1.0, solid_capstyle="round", zorder=3 if g in hi else 2)
    for k in (0, 7, 8):
        if vis[BI[k]]: ax.plot(*P[BI[k]], "o", ms=1.6, color=hi.get("head_pose_points", GRAY), zorder=3)
    fc = np.asarray(f_)
    if np.isfinite(fc[:, 0]).all(): ax.plot(*T2(fc).T, ".", ms=1.0, color=hi.get("face_mesh", "#bdbdbd"))
    for g, k in HAND_OF.items():
        hh = np.asarray(h[k])
        if np.isfinite(hh[:, 0]).all():
            Hp = T2(hh)
            for a_, b_ in HAND_EDGES: ax.plot(*zip(Hp[a_], Hp[b_]), color=hi.get(g, GRAY), lw=0.8 if g in hi else 0.5)
    pl = [P[vis]] + [T2(h[k]) for k in (0, 1) if np.isfinite(np.asarray(h[k])[:, 0]).all()] + ([T2(ghost)[ghost[:, 3] >= 0.3]] if ghost is not None else [])
    pts = np.concatenate(pl); lo, hi_ = pts.min(0) - 0.04, pts.max(0) + 0.04; w, hh_ = hi_ - lo
    R = ((3 * TW + 0.012) * W_IN) / ((HROW - 0.08) * H_IN)
    if w / hh_ < R: w = hh_ * R
    else: hh_ = w / R
    cx, cy = (lo + hi_) / 2; ax.set_xlim(cx - w / 2, cx + w / 2); ax.set_ylim(cy - hh_ / 2, cy + hh_ / 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GRID)
    ax.text(0, -0.03, "Input: 2D keypoints (image coordinates); no image shown" + ("\nDashed: arm before the edit." if ghost is not None else ""), transform=ax.transAxes, fontsize=5.0, color=INK2, va="top")
    bars(fig, [XH + 0.015, top - HROW + 0.07, 0.072, HROW - 0.135], ev)
    cd = Card(fig, [XC, top - HROW + 0.006, 1 - XC, HROW - 0.03], movement_col=False); cd.header("LLM explanation (qwen3.6), checked claim by claim", C_QWEN)
    for r in c.itertuples(): cd.line(int(r.claim_no) + 1, r.text, "ok" if r.narration == "consistent" else r.narration, r.tier, r.effect)
fig.savefig(OUT / "fig4_inference_p2.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "fig4_inference_p2.png", dpi=300, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("saved")
