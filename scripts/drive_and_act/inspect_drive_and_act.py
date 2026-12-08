#!/usr/bin/env python3
"""Data card for the Drive&Act subset: pose frame ranges vs label frame ranges per camera view,
joint availability, and class counts per official split. Reads the zips directly; writes data_cards/."""
from __future__ import annotations
import argparse
import io, json, re, zipfile
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); from ivge.paths import PATHS; DA = PATHS.drive_and_act_zips
OUT = ROOT / "data_cards"

def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # --help only
    zp = zipfile.ZipFile(DA / "iccv_openpose_3d.zip"); za = zipfile.ZipFile(DA / "iccv_activities_3s.zip")
    pose_rows = []
    joint_presence = None; total_frames = 0
    for name in sorted(n for n in zp.namelist() if n.endswith(".csv")):
        rec = re.sub(r"\.ids_1\.openpose\.3d\.csv$", "", name.split("openpose_3d/")[1])
        df = pd.read_csv(io.BytesIO(zp.read(name)))
        pcols = [c for c in df.columns if c.endswith("_p")]
        present = (df[pcols].to_numpy() > 0)
        joint_presence = present.sum(0) if joint_presence is None else joint_presence + present.sum(0)
        total_frames += len(df)
        ts = df["timestamp"].to_numpy()
        pose_rows.append({"recording": rec, "pose_frames": len(df), "frame_id_min": int(df.frame_id.min()), "frame_id_max": int(df.frame_id.max()),
                          "median_dt_ms": float(np.median(np.diff(ts)) * 1000), "frames_with_any_joint": float(present.any(1).mean())})
        del df
    pose = pd.DataFrame(pose_rows)
    joints = pd.DataFrame({"joint": [c[:-2] for c in pcols], "fraction_of_frames_detected": joint_presence / total_frames}).sort_values("fraction_of_frames_detected", ascending=False)
    views = sorted({n.split("/")[1] for n in za.namelist() if n.count("/") >= 2 and n.endswith(".csv")})
    align = []
    for v in views:
        lab = pd.read_csv(io.BytesIO(za.read(f"activities_3s/{v}/midlevel.chunks_90.csv")))
        lab["recording"] = lab.file_id.str.replace(r"\.(ids_\d+|kinect_[a-z]+)$", "", regex=True)
        g = lab.groupby("recording").frame_end.max().rename("label_frame_end_max")
        m = pose.set_index("recording").join(g, how="inner")
        align.append({"view": v, "recordings_matched": len(m), "label_end_le_pose_max": float((m.label_frame_end_max <= m.frame_id_max).mean()),
                      "median_ratio_label_end_to_pose_max": float((m.label_frame_end_max / m.frame_id_max).median())})
    align = pd.DataFrame(align).sort_values("median_ratio_label_end_to_pose_max")
    split_rows = []
    for level in ("tasklevel", "midlevel", "objectlevel"):
        for s in range(3):
            for part in ("train", "val", "test"):
                df = pd.read_csv(io.BytesIO(za.read(f"activities_3s/kinect_color/{level}.chunks_90.split_{s}.{part}.csv")))
                split_rows.append({"level": level, "split": s, "part": part, "chunks": len(df), "classes": df.activity.nunique(),
                                   "participants": ";".join(sorted(map(str, df.participant_id.unique()), key=int))})
    splits = pd.DataFrame(split_rows)
    mid = pd.read_csv(io.BytesIO(za.read("activities_3s/kinect_color/midlevel.chunks_90.csv")))
    classes = mid.activity.value_counts().rename_axis("activity").reset_index(name="chunks")
    OUT.mkdir(exist_ok=True)
    pose.to_csv(OUT / "drive_and_act_pose_recordings.csv", index=False); joints.to_csv(OUT / "drive_and_act_joint_detection.csv", index=False)
    align.to_csv(OUT / "drive_and_act_view_alignment.csv", index=False); splits.to_csv(OUT / "drive_and_act_splits.csv", index=False)
    classes.to_csv(OUT / "drive_and_act_midlevel_classes.csv", index=False)
    print(pose.describe().round(2).to_string()); print(joints.to_string(index=False)); print(align.to_string(index=False))
    print(splits[splits.level == "midlevel"].to_string(index=False)); print(len(classes), "mid-level labels")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
