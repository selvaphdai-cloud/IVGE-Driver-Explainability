#!/usr/bin/env python3
"""Probes with a known cause on Custom Collected Dataset frames, for the State Farm models. As in stage 2 (build_probes.py): for driver frames
(up to --per-class per true class), move the right arm, the left arm or the head to the typical position of each State
Farm class (training drivers of the fold only; 2D inverse kinematics keeping bone lengths) and re-run the frozen
classifier. A probe whose prediction flips to the target class has a known cause: the edited part. For every flipped
probe and body-part group three scores are stored, as in conformal_cause_sets.py: interv (model-check effect against
the source class's typical pose), attr_pop (attribution against the population median) and attr_A (attribution
against the source class's typical pose). One folder per (classifier, fold); resumable."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.state_farm import load as load_sf, get_groups, flatten_features, GROUPS_ALL
from ivge.linear import load_model
from ivge.verify import Verifier
from ivge.evidence import attribution
from ivge.pose_edit import class_targets, move_arm, move_head
from recognition_transfer import MODELS

def make_probes(am, sf, model, fold, per_class, seed):
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold); targets = class_targets(sf.raw["body"], sf.y, tr)
    rng = np.random.default_rng(seed); src = []
    for c in sorted(set(am.y)):
        pool = np.flatnonzero((am.y == c) & am.driver); src += list(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    src = np.sort(np.array(src)); pred_src = model.proba(am.x[src]).argmax(1)
    rows, B, F, H, Q = [], [], [], [], []
    for i, A in zip(src, pred_src):
        b0, f0, h0, q0 = (am.raw[k][i] for k in ("body", "face", "hands", "quality"))
        for edit in ("right_arm", "left_arm", "head"):
            for c in range(10):
                if edit == "head":
                    r = move_head(b0, f0, targets[c])
                    if r is None: continue
                    b1, f1, info = r; h1 = h0; cause = ["head_pose_points"] + (["face_mesh"] if np.isfinite(f0[0, 0]) else [])
                else:
                    side = edit.split("_")[0]; r = move_arm(b0, h0, side, targets[c])
                    if r is None: continue
                    b1, h1, info = r; f1 = f0; cause = [f"{side}_arm"] + ([f"{info['moved_hand_label']}_hand_landmarks"] if info["moved_hand_label"] else [])
                rows.append({"probe_id": len(rows), "sample_index": int(i), "video": am.video[i], "true_class": int(am.y[i]), "source_pred": int(A),
                             "edit": edit, "target_class": c, "null_probe": bool(c == A), "known_cause": ";".join(cause), **info})
                B.append(b1); F.append(f1); H.append(h1); Q.append(q0)
    x, _ = flatten_features(np.stack(B), np.stack(F), np.stack(H), np.stack(Q), normalization="torso", visibility_threshold=0.3, groups=GROUPS_ALL)
    x = x.astype(np.float32); p = model.proba(x); df = pd.DataFrame(rows)
    df["new_pred"] = p.argmax(1); df["flipped_to_target"] = (df.new_pred == df.target_class) & ~df.null_probe
    df["prediction_changed"] = df.new_pred != df.source_pred
    return df, x, src

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--budget-s", type=float, default=150); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    sf = load_sf(); am = amrita.load("harmonised"); groups, detc = get_groups(sf.names, "v3")
    for kind, M in MODELS.items():
        for fold in range(5):
            d = a.out / f"{kind}_fold{fold}"
            if (d / "scores.csv").exists(): continue
            if time.time() - t0 > a.budget_s: print("stopping; rerun to continue", flush=True); return
            d.mkdir(exist_ok=True); model = load_model(M, fold); tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
            df, x, src = make_probes(am, sf, model, fold, a.per_class, 20261206)
            df.to_csv(d / "probes.csv", index=False); np.savez_compressed(d / "probe_x.npz", x=x)
            ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=7, detection_cols=detc); rows = []
            for _, r in df[df.flipped_to_target].iterrows():
                xi = x[r.probe_id]; A, Bc = int(r.source_pred), int(r.new_pred); cause = set(r.known_cause.split(";"))
                ap_ = attribution(model, xi, ver.ref["population"], Bc, A, groups); aa = attribution(model, xi, ver.ref[f"class_{A}"], Bc, A, groups)
                for g in groups:
                    t = ver.test(xi, g, Bc, A, reference=f"class_{A}")
                    rows.append({"clf": kind, "fold": fold, "probe_id": int(r.probe_id), "video": r.video, "sample_index": int(r.sample_index), "edit": r.edit,
                                 "group": g, "is_cause": g in cause, "status": t.status, "tier": t.tier, "interv": t.effect if t.status != "undetected" else np.nan,
                                 "attr_pop": ap_[g]["observed"] + ap_[g]["missingness"], "attr_A": aa[g]["observed"] + aa[g]["missingness"],
                                 "detected": t.status != "undetected"})
            pd.DataFrame(rows).to_csv(d / "scores.csv", index=False)
            nn = df[~df.null_probe]; nl = df[df.null_probe]
            summ = {"source_frames": int(len(src)), "probes": int(len(nn)), "flipped": int(nn.flipped_to_target.sum()),
                    "flip_rate_by_edit": nn.groupby("edit").flipped_to_target.mean().round(3).to_dict(),
                    "null_probe_prediction_unchanged": float((~nl.prediction_changed).mean())}
            (d / "summary.json").write_text(json.dumps(summ, indent=2)); print(kind, fold, summ, f"{time.time()-t0:.0f}s", flush=True)
    print("all done")

if __name__ == "__main__":
    main()
