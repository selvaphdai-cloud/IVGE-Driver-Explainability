"""Drive&Act helpers: data access, body-part x window groups, 3D pose predicates per window, features from (edited) sequences,
and contrastive evidence (group and group x window Shapley values relative to the runner-up class's typical pose)."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JOINTS = ["nose", "rEye", "lEye", "rEar", "neck", "rShoulder", "lShoulder", "rElbow", "lElbow", "rWrist", "lWrist", "midHip", "rHip", "lHip"]
GROUPS = ["head", "torso", "right_arm", "left_arm"]; WINDOWS = ["start", "middle", "end"]
GROUP_JOINTS = {"head": ["nose", "rEye", "lEye", "rEar"], "torso": ["neck", "rShoulder", "lShoulder", "midHip", "rHip", "lHip"],
                "right_arm": ["rElbow", "rWrist"], "left_arm": ["lElbow", "lWrist"]}
GROUP_DESCRIPTIONS = {"head": "nose, eyes and ear relative to the neck", "torso": "neck displacement (leaning), shoulders and hips",
                      "right_arm": "right elbow and wrist", "left_arm": "left elbow and wrist"}
PREDICATES = {  # name: (group, unit, description); computed per window from the features
    "right_wrist_height": ("right_arm", "shoulder widths", "height of the right wrist relative to the neck (negative = below)"),
    "left_wrist_height": ("left_arm", "shoulder widths", "height of the left wrist relative to the neck (negative = below)"),
    "right_wrist_forward": ("right_arm", "shoulder widths", "how far forward the right wrist is from the neck"),
    "left_wrist_forward": ("left_arm", "shoulder widths", "how far forward the left wrist is from the neck"),
    "right_wrist_to_head": ("right_arm", "shoulder widths", "distance from the right wrist to the nose"),
    "left_wrist_to_head": ("left_arm", "shoulder widths", "distance from the left wrist to the nose"),
    "right_hand_speed": ("right_arm", "shoulder widths per frame", "mean speed of the right wrist"),
    "left_hand_speed": ("left_arm", "shoulder widths per frame", "mean speed of the left wrist"),
    "head_turn": ("head", "shoulder widths", "sideways offset of the nose (positive = towards the driver's right shoulder)"),
    "head_height": ("head", "shoulder widths", "height of the nose above the neck (smaller = head lowered)"),
    "lean_forward": ("torso", "shoulder widths", "forward displacement of the neck from its usual position"),
    "lean_sideways": ("torso", "shoulder widths", "sideways displacement of the neck (positive = towards the driver's right)"),
}

def pretty(c: str) -> str:
    return c.replace("_", " ")

@dataclass
class DnA:
    x: np.ndarray; meta: pd.DataFrame; fidx: pd.DataFrame; classes: list; seq: np.ndarray | None; root: Path

def load(with_seq: bool = False) -> DnA:
    P = ROOT / (ROOT / "logs/current_dna_prepared.txt").read_text().strip()
    return DnA(np.load(P / "features.npz")["x"], pd.read_csv(P / "meta.csv"), pd.read_csv(P / "feature_index.csv"),
               json.loads((P / "classes.json").read_text()), np.load(P / "sequences.npz")["seq"] if with_seq else None, P)

def groups(fidx: pd.DataFrame) -> tuple[dict, dict]:
    """(whole groups, group@window partition)."""
    whole = {g: np.flatnonzero(fidx.group == g) for g in GROUPS}
    part = {f"{g}@{w}": np.flatnonzero((fidx.group == g) & (fidx.window == w)) for g in GROUPS for w in WINDOWS}
    assert sum(len(v) for v in part.values()) == len(fidx)
    return whole, part

def _col(fidx, x, name):
    return x[..., fidx.feature.tolist().index(name)]

def predicates(x: np.ndarray, fidx: pd.DataFrame) -> dict:
    """Per window predicate values for one feature vector (or a batch): {name: array[..., 3]}."""
    out = {}
    for w_i, w in enumerate(WINDOWS):
        c = lambda n: _col(fidx, x, f"{n}_{w}")
        vals = {"right_wrist_height": c("rWrist_y"), "left_wrist_height": c("lWrist_y"), "right_wrist_forward": c("rWrist_z"), "left_wrist_forward": c("lWrist_z"),
                "right_wrist_to_head": np.sqrt((c("rWrist_x") - c("nose_x")) ** 2 + (c("rWrist_y") - c("nose_y")) ** 2 + (c("rWrist_z") - c("nose_z")) ** 2),
                "left_wrist_to_head": np.sqrt((c("lWrist_x") - c("nose_x")) ** 2 + (c("lWrist_y") - c("nose_y")) ** 2 + (c("lWrist_z") - c("nose_z")) ** 2),
                "right_hand_speed": c("rWrist_speed"), "left_hand_speed": c("lWrist_speed"), "head_turn": c("nose_x"), "head_height": c("nose_y"),
                "lean_forward": c("neck_dz"), "lean_sideways": c("neck_dx")}
        for k, v in vals.items(): out.setdefault(k, []).append(v)
    return {k: np.stack(v, -1) for k, v in out.items()}

def features_from_seq(seq: np.ndarray, n_frames: int) -> np.ndarray:
    """Features (same layout as prepare_drive_and_act.py) from a 30-frame sequence; speeds rescaled to original frames."""
    T = seq.shape[0]; f = []
    for w in np.array_split(np.arange(T), 3):
        S = seq[w]
        with np.errstate(all="ignore"):
            mu = np.nanmean(S, 0); sp = np.nanmean(np.linalg.norm(np.diff(S, axis=0), axis=-1), 0) * (T - 1) / max(n_frames - 1, 1)
        f.append(np.concatenate([mu, sp[:, None]], 1).ravel())
    return np.concatenate(f).astype(np.float32)

def class_refs(x_train, y_train):
    pop = np.nanmedian(x_train, 0); pop = np.where(np.isfinite(pop), pop, 0.0); refs = {}
    for c in np.unique(y_train):
        cm = np.nanmedian(x_train[y_train == c], 0); refs[int(c)] = np.where(np.isfinite(cm), cm, pop)
    return pop, refs

def evidence(x, model, fidx, classes, refs, pred_by_class, part_groups):
    """Contrastive evidence for one chunk (real or probe)."""
    from .evidence import attribution
    p = model.proba(x[None])[0]; order = np.argsort(-p); yh, y2 = int(order[0]), int(order[1])
    att = attribution(model, x, refs[y2], yh, y2, part_groups)
    gl = []
    for k, g in enumerate(GROUPS):
        cols = np.concatenate([part_groups[f"{g}@{w}"] for w in WINDOWS]); xyz = cols[~fidx.stat.iloc[cols].str.contains("speed").to_numpy()]
        byw = {w: round(att[f"{g}@{w}"]["observed"], 3) for w in WINDOWS}
        gl.append({"id": f"G{k+1}", "group": g, "description": GROUP_DESCRIPTIONS[g], "detected_fraction": round(float(np.isfinite(x[xyz]).mean()), 2),
                   "contribution_to_prediction_vs_runner_up": round(sum(att[f"{g}@{w}"]["observed"] for w in WINDOWS), 3),
                   "contribution_by_window": byw,
                   "contribution_from_missing_detections": round(sum(att[f"{g}@{w}"]["missingness"] for w in WINDOWS), 3)})
    pv = predicates(x, fidx); pl = []
    for k, (name, (g, unit, desc)) in enumerate(PREDICATES.items()):
        v = pv[name]
        pl.append({"id": f"P{k+1}", "name": name, "group": g, "unit": unit, "description": desc,
                   "value_by_window": {w: (round(float(v[i]), 2) if np.isfinite(v[i]) else None) for i, w in enumerate(WINDOWS)},
                   "typical_for_predicted_class": {w: round(float(pred_by_class[name][yh][i]), 2) for i, w in enumerate(WINDOWS)},
                   "typical_for_runner_up_class": {w: round(float(pred_by_class[name][y2][i]), 2) for i, w in enumerate(WINDOWS)}})
    return {"prediction": {"class_id": yh, "name": pretty(classes[yh]), "probability": round(float(p[yh]), 3)},
            "runner_up": {"class_id": y2, "name": pretty(classes[y2]), "probability": round(float(p[y2]), 3)},
            "groups": gl, "predicates": pl, "attribution_reference": "runner_up_class_median", "_attribution_check": att["_check_total"]}

def predicate_medians_by_class(x_train, y_train, fidx):
    pv = predicates(x_train, fidx); out = {}
    for name, v in pv.items():
        out[name] = {int(c): np.nan_to_num(np.nanmedian(v[y_train == c], 0)) for c in np.unique(y_train)}
    return out
