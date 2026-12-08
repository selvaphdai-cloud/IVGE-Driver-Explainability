#!/usr/bin/env python3
"""Drive&Act: cut the 3D OpenPose body pose into the official 3-second mid-level chunks (inner-mirror frame index) and build
windowed pose features for keypoint classifiers with body-part x time-window interventions.
Per recording, joints are expressed in a body frame (origin at the neck; up = median neck-minus-midHip; lateral = median
right-minus-left shoulder, orthogonalised; forward = their cross product) and scaled by the median shoulder width.
Each chunk is split into three equal thirds (start, middle, end). Per third and joint: mean x, y, z and mean speed; the neck
carries its displacement from the recording's median neck position (leaning) instead of a relative position.
Writes results/<ts>_drive_and_act_prepared/: sequences.npz (chunks resampled to 30 frames, for figures and probes), meta.csv,
features.npz, feature_index.csv (feature -> joint, group, window, statistic)."""
from __future__ import annotations
import argparse
import io, json, re, sys, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); from ivge.paths import PATHS; DA = PATHS.drive_and_act_zips
JOINTS = ["nose", "rEye", "lEye", "rEar", "neck", "rShoulder", "lShoulder", "rElbow", "lElbow", "rWrist", "lWrist", "midHip", "rHip", "lHip"]
GROUP = {"nose": "head", "rEye": "head", "lEye": "head", "rEar": "head", "neck": "torso", "rShoulder": "torso", "lShoulder": "torso",
         "midHip": "torso", "rHip": "torso", "lHip": "torso", "rElbow": "right_arm", "rWrist": "right_arm", "lElbow": "left_arm", "lWrist": "left_arm"}
WINDOWS = ["start", "middle", "end"]; T = 30

def body_frame(P, ok):
    J = {j: i for i, j in enumerate(JOINTS)}
    def med(j): v = P[ok[:, J[j]], J[j]]; return np.median(v, 0) if len(v) else np.full(3, np.nan)
    up = med("neck") - med("midHip"); up /= np.linalg.norm(up)
    lat = med("rShoulder") - med("lShoulder"); sw = np.linalg.norm(lat); lat -= up * (lat @ up); lat /= np.linalg.norm(lat)
    fwd = np.cross(up, lat); return np.stack([lat, up, fwd]), sw, med("neck")

def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # --help only
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_drive_and_act_prepared"; out.mkdir(parents=True)
    zp = zipfile.ZipFile(DA / "iccv_openpose_3d.zip"); za = zipfile.ZipFile(DA / "iccv_activities_3s.zip")
    lab = pd.read_csv(io.BytesIO(za.read("activities_3s/inner_mirror/midlevel.chunks_90.csv")))
    lab["recording"] = lab.file_id.str.replace(r"\.ids_1$", "", regex=True)
    for s in range(3):
        lab[f"split{s}"] = ""
        for part in ("train", "val", "test"):
            d = pd.read_csv(io.BytesIO(za.read(f"activities_3s/inner_mirror/midlevel.chunks_90.split_{s}.{part}.csv")))
            key = set(zip(d.file_id, d.annotation_id, d.chunk_id, d.frame_start))
            lab.loc[[k in key for k in zip(lab.file_id, lab.annotation_id, lab.chunk_id, lab.frame_start)], f"split{s}"] = part
    seqs, feats, metas = [], [], []
    for rec, L in lab.groupby("recording"):
        name = f"openpose_3d/{rec}.ids_1.openpose.3d.csv"; df = pd.read_csv(io.BytesIO(zp.read(name))).set_index("frame_id")
        P = np.stack([df[[f"{j}_x", f"{j}_y", f"{j}_z"]].to_numpy(float) for j in JOINTS], 1)   # frames x joints x 3
        ok = np.stack([df[f"{j}_p"].to_numpy() > 0 for j in JOINTS], 1)
        R, sw, neck0 = body_frame(P, ok); fid = df.index.to_numpy()
        B = np.where(ok[..., None], P, np.nan)
        neck = B[:, JOINTS.index("neck")]
        rel = (B - neck[:, None, :]) @ R.T / sw                                    # relative to neck, body frame, shoulder widths
        rel[:, JOINTS.index("neck")] = (neck - neck0) @ R.T / sw                   # neck: displacement from its median position
        for _, r in L.iterrows():
            m = (fid >= r.frame_start) & (fid <= r.frame_end); X = rel[m]
            if len(X) < 6 or np.isfinite(X).all(-1).any(-1).mean() < 0.5:
                continue
            t = np.linspace(0, len(X) - 1, T)
            seq = np.stack([[np.interp(t, np.flatnonzero(np.isfinite(X[:, j, c])), X[np.isfinite(X[:, j, c]), j, c]) if np.isfinite(X[:, j, c]).sum() >= 2
                             else np.full(T, np.nan) for c in range(3)] for j in range(len(JOINTS))], 0).transpose(2, 0, 1)
            thirds = np.array_split(np.arange(len(X)), 3); f = []
            for w in thirds:
                Xw = X[w]
                with np.errstate(all="ignore"):
                    mu = np.nanmean(Xw, 0); sp = np.nanmean(np.linalg.norm(np.diff(Xw, axis=0), axis=-1), 0) if len(Xw) > 1 else np.full(len(JOINTS), np.nan)
                f.append(np.concatenate([mu, sp[:, None]], 1).ravel())
            seqs.append(seq.astype(np.float32)); feats.append(np.concatenate(f).astype(np.float32))
            metas.append({"recording": rec, "participant": int(r.participant_id), "annotation_id": int(r.annotation_id), "chunk_id": int(r.chunk_id),
                          "frame_start": int(r.frame_start), "frame_end": int(r.frame_end), "n_frames": int(m.sum()), "activity": r.activity,
                          **{f"split{s}": r[f"split{s}"] for s in range(3)}, "shoulder_width_m": float(sw)})
        print(rec, len(L), flush=True)
    names, idx = [], []
    for w in WINDOWS:
        for j in JOINTS:
            for st in (["dx", "dy", "dz"] if j == "neck" else ["x", "y", "z"]) + ["speed"]:
                names.append(f"{j}_{st}_{w}"); idx.append({"feature": names[-1], "joint": j, "group": GROUP[j], "window": w, "stat": st})
    M = pd.DataFrame(metas); classes = sorted(M.activity.unique()); M["y"] = M.activity.map({c: i for i, c in enumerate(classes)})
    np.savez_compressed(out / "sequences.npz", seq=np.stack(seqs)); np.savez_compressed(out / "features.npz", x=np.stack(feats))
    M.to_csv(out / "meta.csv", index=False); pd.DataFrame(idx).to_csv(out / "feature_index.csv", index=False)
    (out / "classes.json").write_text(json.dumps(classes)); (ROOT / "logs/current_dna_prepared.txt").write_text(str(out.relative_to(ROOT)))
    print(json.dumps({"chunks": len(M), "dropped": int(len(lab) - len(M)), "features": len(names), "classes": len(classes)}))

if __name__ == "__main__":
    main()
