"""State Farm inputs: extracted MediaPipe keypoints (scripts/state_farm/extract_keypoints.py), driver-disjoint folds
(scripts/state_farm/make_folds.py) and the feature flattening shared with KG-NAR."""
from __future__ import annotations
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

from .feature_utils import BODY_IDS, FACE_IDS, flatten_features  # noqa: E402
from .paths import PATHS

CLASS_NAMES = {0: "safe driving", 1: "texting right", 2: "phone call right", 3: "texting left", 4: "phone call left",
               5: "operating radio", 6: "drinking", 7: "reaching behind", 8: "hair and makeup", 9: "talking to passenger"}
GROUPS_ALL = ("body", "face", "hands", "quality")
# MediaPipe pose ids (anatomical sides): 0 nose, 7/8 ears, 9/10 mouth corners, 11/12 shoulders, 13/14 elbows,
# 15/16 wrists, 17-22 pinky/index/thumb (odd = left, even = right).
POSE_HEAD = (0, 7, 8, 9, 10)
POSE_TORSO = (11, 12)
POSE_LEFT_ARM = (13, 15, 17, 19, 21)
POSE_RIGHT_ARM = (14, 16, 18, 20, 22)

@dataclass
class StateFarm:
    meta: pd.DataFrame
    raw: dict
    x: np.ndarray
    names: list
    y: np.ndarray
    folds: pd.DataFrame

def load(normalization: str = "torso") -> StateFarm:
    feats = PATHS.state_farm_features
    meta = pd.read_csv(feats / "metadata.csv", dtype=str, keep_default_na=False)
    raw = {n: np.load(feats / f"{n}.npy") for n in ("body", "face", "hands", "quality")}
    x, names = flatten_features(raw["body"], raw["face"], raw["hands"], raw["quality"], normalization=normalization,
                                visibility_threshold=0.3, groups=GROUPS_ALL)
    y = meta.class_label.str.extract(r"c(\d+)", expand=False).astype(int).to_numpy()
    folds = pd.read_csv(PATHS.state_farm_folds)
    assert (folds.sample_index.to_numpy() == np.arange(len(y))).all()
    return StateFarm(meta, raw, x.astype(np.float32), names, y, folds)

def body_cols(names, ids, with_visibility=True):
    keep = ("x", "y", "z", "visibility") if with_visibility else ("x", "y", "z")
    return [i for i, n in enumerate(names) if n.startswith("body_") and int(n.split("_")[1]) in ids and n.split("_")[2] in keep]

def hand_cols(names, side_label):
    return [i for i, n in enumerate(names) if n.startswith(f"hand_{side_label}_")]

def face_cols(names):
    return [i for i, n in enumerate(names) if n.startswith("face_")]

def quality_cols(names):
    q = {"pose_detected", "face_detected", "left_hand_detected", "right_hand_detected", "brightness", "contrast", "blur_log"}
    return [i for i, n in enumerate(names) if n in q]

def body_part_groups(names, hand_label_for_right: str, hand_label_for_left: str) -> dict:
    """Anatomical body-part groups over feature columns. Hand labels are passed in because MediaPipe's
    handedness label may be mirrored relative to the driver's anatomy (checked in check_hand_sides.py)."""
    return {
        "head_and_face": body_cols(names, POSE_HEAD) + face_cols(names),
        "right_arm_and_hand": body_cols(names, POSE_RIGHT_ARM) + hand_cols(names, hand_label_for_right),
        "left_arm_and_hand": body_cols(names, POSE_LEFT_ARM) + hand_cols(names, hand_label_for_left),
        "shoulders": body_cols(names, POSE_TORSO),
        "image_quality_flags": quality_cols(names),
    }


GROUP_SET_VERSION = "v2_eight_groups"

def body_part_groups_v2(names, hand_label_for_right: str = "right", hand_label_for_left: str = "left") -> tuple[dict, dict]:
    """Eight groups. Returns (groups, detection_cols): detection is judged on coordinate columns only,
    because pose visibility columns are never missing."""
    g = {
        "head_pose_points": body_cols(names, POSE_HEAD),
        "face_mesh": face_cols(names),
        "right_arm": body_cols(names, POSE_RIGHT_ARM),
        "right_hand_landmarks": hand_cols(names, hand_label_for_right),
        "left_arm": body_cols(names, POSE_LEFT_ARM),
        "left_hand_landmarks": hand_cols(names, hand_label_for_left),
        "shoulders": body_cols(names, POSE_TORSO),
        "image_quality_flags": quality_cols(names),
    }
    det = {k: [c for c in v if not names[c].endswith("_visibility")] for k, v in g.items()}
    return g, det

def body_part_groups_v3(names) -> tuple[dict, dict]:
    """As v2, but a partition: v2 put the face_detected flag in both face_mesh and image_quality_flags, which
    double-counted it in group contributions. Here face_detected belongs to image_quality_flags only."""
    g, _ = body_part_groups_v2(names); q = set(quality_cols(names))
    g["face_mesh"] = [c for c in g["face_mesh"] if c not in q]
    allc = [c for v in g.values() for c in v]
    assert len(allc) == len(set(allc)) == len(names), "groups must partition the features"
    det = {k: [c for c in v if not names[c].endswith("_visibility")] for k, v in g.items()}
    return g, det

def get_groups(names, group_set: str = "v3") -> tuple[dict, dict]:
    return {"v2": body_part_groups_v2, "v3": body_part_groups_v3}[group_set](names)
