#!/usr/bin/env python3
"""Kinect colour frames for selected Drive&Act clips (illustration only; never given to a model). Each camera numbers its frames
separately: the pose clips use the inner-mirror frame numbers, so each clip is looked up by (recording, annotation_id, chunk_id) in
activities_3s/kinect_color/midlevel.chunks_90.csv, which gives the same segment in Kinect frame numbers. Three frames are taken at
3/29, 15/29 and 26/29 of the segment, the relative positions of pose keyframes 3, 15 and 26 of the 30 resampled frames, and
extracted with ffmpeg (Kinect colour video: 960x540, 15 fps). Writes results/<ts>_dna_kinect_color_frames/ (frames.csv and JPEGs)
and logs/current_dna_kinect_frames.txt. Usage: extract_kinect_frames.py --samples 6152 2782 1624 7537 7329 1334"""
from __future__ import annotations
import argparse, io, subprocess, sys, zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.paths import PATHS
FPS = 15; KEYS = {"start": 3, "middle": 15, "end": 26}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", type=int, nargs="+", required=True); a = ap.parse_args()
    meta = dna.load().meta
    with zipfile.ZipFile(PATHS.drive_and_act_zips / "iccv_activities_3s.zip") as z:
        k = pd.read_csv(io.BytesIO(z.read("activities_3s/kinect_color/midlevel.chunks_90.csv")))
    k["recording"] = k.file_id.str.replace(r"\.kinect_color$", "", regex=True)
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_dna_kinect_color_frames"; out.mkdir(parents=True); rows = []
    for i in a.samples:
        m = meta.iloc[i]; r = k[(k.recording == m.recording) & (k.annotation_id == m.annotation_id) & (k.chunk_id == m.chunk_id)]
        if r.empty: print("no Kinect segment for clip", i); continue
        fs, fe = int(r.frame_start.iloc[0]), int(r.frame_end.iloc[0]); video = PATHS.drive_and_act_kinect_color / f"{m.recording}.kinect_color.mp4"
        for name, p in KEYS.items():
            kf = fs + round(p / 29 * (fe - fs)); t = kf / FPS; f = f"clip{i}_{name}_k{kf}.jpg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out / f)], check=True)
            rows.append({"sample_index": i, "recording": m.recording, "annotation_id": int(m.annotation_id), "chunk_id": int(m.chunk_id), "keyframe": name,
                         "pose_frame_index": p, "kinect_frame": kf, "time_s": round(t, 3), "file": f})
    pd.DataFrame(rows).to_csv(out / "frames.csv", index=False)
    (out / "README.md").write_text("Kinect colour frames (960x540, 15 fps) for Drive&Act clips; see scripts/drive_and_act/extract_kinect_frames.py. "
                                   "Frames show participants' faces: use under the Drive&Act terms.\n")
    (ROOT / "logs" / "current_dna_kinect_frames.txt").write_text(str(out.relative_to(ROOT))); print(out, len(rows))

if __name__ == "__main__":
    main()
