#!/usr/bin/env python3
"""Does MediaPipe's hand label ("left"/"right") match the driver's anatomical side? Compares each detected
hand's wrist (hand point 0) with the pose model's anatomical left (15) and right (16) wrists, in image coordinates."""
from __future__ import annotations
import argparse
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
argparse.ArgumentParser(description=__doc__).parse_args()  # --help only
from ivge.state_farm import load, BODY_IDS

sf = load(); body, hands = sf.raw["body"], sf.raw["hands"]
lw, rw = BODY_IDS.index(15), BODY_IDS.index(16)
ok_pose = (body[:, lw, 3] >= 0.3) & (body[:, rw, 3] >= 0.3)
res = {}
for side, label in ((0, "left"), (1, "right")):
    det = np.isfinite(hands[:, side, 0, 0]) & ok_pose
    hw = hands[det, side, 0, :2]
    d_l = np.linalg.norm(hw - body[det, lw, :2], axis=1); d_r = np.linalg.norm(hw - body[det, rw, :2], axis=1)
    res[f"mediapipe_label_{label}"] = {"images_compared": int(det.sum()), "closer_to_anatomical_left_wrist": float((d_l < d_r).mean()),
                                       "closer_to_anatomical_right_wrist": float((d_r < d_l).mean()),
                                       "median_distance_to_matched_wrist_px_fraction": float(np.median(np.minimum(d_l, d_r)))}
out = ROOT / "data_cards" / "state_farm_hand_side_check.json"; out.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
