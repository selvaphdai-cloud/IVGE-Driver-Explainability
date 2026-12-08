"""Custom Collected Dataset (recorded at Amrita Vishwa Vidyapeetham) as an external test set for the State Farm models.
Keypoints are extracted with the same MediaPipe models as State Farm (scripts/state_farm/extract_keypoints.py --dataset custom).

Aspect harmonisation: MediaPipe returns x and z in units of image width and y in units of image height. State Farm
images are 640x480 (4:3), Custom Collected Dataset frames 1920x1080 (16:9), so the same pixel geometry gives different normalised x.
'harmonised' rescales Custom Collected Dataset x and z by (16/9)/(4/3) = 4/3, so that one unit of x relative to y means the same as
in State Farm. 'as_extracted' keeps the release's values (used for the 17 Nov transfer numbers).

Driver check: the dashcam faces the cabin and the driver sits on the image left. In some 'talking to passenger'
frames the single-person pose model locked onto the passenger; frames whose shoulder midpoint lies in the right
half of the image are flagged (driver_detected=False) and excluded from the main analyses."""
from __future__ import annotations
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

from .state_farm import flatten_features, GROUPS_ALL, BODY_IDS, CLASS_NAMES  # noqa: E402
from .paths import PATHS

IMAGES = PATHS.custom_images
SF_ASPECT, AM_ASPECT = 640 / 480, 1920 / 1080
K_ASPECT = AM_ASPECT / SF_ASPECT

@dataclass
class Amrita:
    meta: pd.DataFrame
    raw: dict
    x: np.ndarray
    names: list
    y: np.ndarray
    video: np.ndarray
    driver: np.ndarray   # True when the detected skeleton is the driver (or no skeleton at all)

def load(aspect: str = "harmonised") -> Amrita:
    d = PATHS.custom_features
    meta = pd.read_csv(d / "metadata.csv", dtype=str, keep_default_na=False)
    raw = {n: np.load(d / f"{n}.npy").astype(np.float32) for n in ("body", "face", "hands", "quality")}
    ls, rs = BODY_IDS.index(11), BODY_IDS.index(12)
    mid = (raw["body"][:, ls, 0] + raw["body"][:, rs, 0]) / 2
    driver = ~(mid > 0.5)
    if aspect == "harmonised":
        for k in ("body", "face", "hands"):
            raw[k][..., 0] *= K_ASPECT; raw[k][..., 2] *= K_ASPECT
    elif aspect != "as_extracted":
        raise ValueError(aspect)
    x, names = flatten_features(raw["body"], raw["face"], raw["hands"], raw["quality"], normalization="torso",
                                visibility_threshold=0.3, groups=GROUPS_ALL)
    y = meta.class_label.str.extract(r"c(\d+)", expand=False).astype(int).to_numpy()
    video = meta.relative_path.str.extract(r"/(Video \d+)_", expand=False).to_numpy()
    return Amrita(meta, raw, x.astype(np.float32), names, y, video, driver)
