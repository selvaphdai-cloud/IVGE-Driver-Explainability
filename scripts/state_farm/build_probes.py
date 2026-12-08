#!/usr/bin/env python3
"""Generated probes with known causes. For held-out images of one fold, move one body part (right arm,
left arm or head) to the typical position of each other class (training drivers only) and re-run the frozen
classifier. A probe whose prediction flips to the target class has a known cause: the edited body part.
Probes towards the already-predicted class are null probes. Stage 'generate' writes probes.csv and probe_x.npz."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, body_part_groups_v2, flatten_features, GROUPS_ALL
from ivge.linear import PortableLogReg, load_model
from ivge.pose_edit import class_targets, move_arm, move_head

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--models", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    sf = load(); model = load_model(a.models, a.fold)
    fold = sf.folds.fold.to_numpy(); tr = np.flatnonzero(fold != a.fold); te = np.flatnonzero(fold == a.fold)
    targets = class_targets(sf.raw["body"], sf.y, tr)
    rng = np.random.default_rng(a.seed); src = []
    for c in range(10):
        pool = te[sf.y[te] == c]; src += list(rng.choice(pool, size=min(a.per_class, len(pool)), replace=False))
    src = np.sort(np.array(src)); pred_src = model.proba(sf.x[src]).argmax(1)
    rows, bodies, faces, hands, quals = [], [], [], [], []
    for i, A in zip(src, pred_src):
        b0, f0, h0, q0 = (sf.raw[k][i] for k in ("body", "face", "hands", "quality"))
        for edit in ("right_arm", "left_arm", "head"):
            for c in range(10):
                if edit == "head":
                    r = move_head(b0, f0, targets[c]);
                    if r is None: continue
                    b1, f1, info = r; h1 = h0
                    cause = ["head_pose_points"] + (["face_mesh"] if np.isfinite(f0[0, 0]) else [])
                else:
                    side = edit.split("_")[0]; r = move_arm(b0, h0, side, targets[c])
                    if r is None: continue
                    b1, h1, info = r; f1 = f0
                    cause = [f"{side}_arm"] + ([f"{info['moved_hand_label']}_hand_landmarks"] if info["moved_hand_label"] else [])
                rows.append({"probe_id": len(rows), "sample_index": int(i), "driver": sf.meta.subject_id[i], "true_class": int(sf.y[i]),
                             "source_pred": int(A), "edit": edit, "target_class": c, "null_probe": bool(c == A), "known_cause": ";".join(cause), **info})
                bodies.append(b1); faces.append(f1); hands.append(h1); quals.append(q0)
    x, _ = flatten_features(np.stack(bodies), np.stack(faces), np.stack(hands), np.stack(quals), normalization="torso",
                            visibility_threshold=0.3, groups=GROUPS_ALL)
    p = model.proba(x.astype(np.float32)); df = pd.DataFrame(rows)
    df["new_pred"] = p.argmax(1); df["p_target_after"] = p[np.arange(len(df)), df.target_class]
    df["flipped_to_target"] = (df.new_pred == df.target_class) & ~df.null_probe
    df["prediction_changed"] = df.new_pred != df.source_pred
    df.to_csv(a.out / "probes.csv", index=False); np.savez_compressed(a.out / "probe_x.npz", x=x.astype(np.float32))
    nn = df[~df.null_probe]; nl = df[df.null_probe]
    summ = {"source_images": int(len(src)), "probes": int(len(nn)), "null_probes": int(len(nl)),
            "flip_rate_by_edit": nn.groupby("edit").flipped_to_target.mean().round(3).to_dict(),
            "flipped_probes": int(nn.flipped_to_target.sum()),
            "null_probe_prediction_unchanged": float((~nl.prediction_changed).mean()),
            "arm_target_reached_rate": float(nn[nn.edit != "head"].target_reached.mean()),
            "max_bone_length_change": float(nn[nn.edit != "head"][["upper_arm_change", "forearm_change"]].max().max())}
    by = nn.pivot_table(index="target_class", columns="edit", values="flipped_to_target", aggfunc="mean").round(3)
    by.to_csv(a.out / "flip_rate_by_target_class.csv"); (a.out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2)); print(by.to_string())

if __name__ == "__main__":
    main()
