"""Evidence layer: pose predicates (the vocabulary the LLM may use) and exact per-group attributions of the
linear model's margin between the predicted class and the runner-up. All geometry is computed in
aspect-corrected image coordinates (State Farm images are 640 x 480) and expressed in shoulder widths."""
from __future__ import annotations
import numpy as np, pandas as pd
from .state_farm import BODY_IDS, FACE_IDS, CLASS_NAMES

ASPECT = 640 / 480
VIS = 0.3
B = {k: BODY_IDS.index(k) for k in BODY_IDS}

GROUP_DESCRIPTIONS = {
    "head_pose_points": "nose, ears and mouth corners from the body-pose model",
    "face_mesh": "detailed face landmarks (eyes, lips, face outline); missing when no face is detected",
    "right_arm": "right elbow, wrist and finger tips from the body-pose model",
    "right_hand_landmarks": "21 detailed landmarks of the hand the hand model labels 'right'",
    "left_arm": "left elbow, wrist and finger tips from the body-pose model",
    "left_hand_landmarks": "21 detailed landmarks of the hand the hand model labels 'left'",
    "shoulders": "both shoulders (used to normalise the pose, so they vary little)",
    "image_quality_flags": "whether pose, face and each hand were detected, plus image brightness, contrast and blur",
}

PREDICATES = {  # name: (group, unit, description)
    "right_wrist_to_right_ear": ("right_arm", "shoulder widths", "distance from right wrist to right ear"),
    "left_wrist_to_left_ear": ("left_arm", "shoulder widths", "distance from left wrist to left ear"),
    "right_wrist_to_mouth": ("right_arm", "shoulder widths", "distance from right wrist to mouth"),
    "left_wrist_to_mouth": ("left_arm", "shoulder widths", "distance from left wrist to mouth"),
    "right_wrist_below_shoulders": ("right_arm", "shoulder widths", "how far the right wrist is below the shoulder line"),
    "left_wrist_below_shoulders": ("left_arm", "shoulder widths", "how far the left wrist is below the shoulder line"),
    "right_wrist_horizontal": ("right_arm", "shoulder widths", "horizontal offset of the right wrist from the shoulder midpoint (positive = image right)"),
    "left_wrist_horizontal": ("left_arm", "shoulder widths", "horizontal offset of the left wrist from the shoulder midpoint (positive = image right)"),
    "right_elbow_angle": ("right_arm", "degrees", "right elbow angle (180 = straight arm)"),
    "left_elbow_angle": ("left_arm", "degrees", "left elbow angle (180 = straight arm)"),
    "head_horizontal": ("head_pose_points", "shoulder widths", "horizontal offset of the nose from the shoulder midpoint (positive = image right)"),
    "head_height": ("head_pose_points", "shoulder widths", "height of the nose above the shoulder line (smaller = head lowered)"),
    "head_roll": ("face_mesh", "degrees", "tilt of the line between the eyes (0 = level)"),
}
DETECTION = ("pose_detected", "face_detected", "left_hand_detected", "right_hand_detected")

def _pts(body):
    p = body[..., :2].astype(np.float64).copy(); p[..., 0] *= ASPECT
    p[body[..., 3] < VIS] = np.nan
    return p

def predicates(body: np.ndarray, face: np.ndarray) -> pd.DataFrame:
    p = _pts(body); ls, rs = p[:, B[11]], p[:, B[12]]
    mid = (ls + rs) / 2; sw = np.linalg.norm(ls - rs, axis=1); sw[~(sw > 1e-4)] = np.nan
    d = lambda a, b: np.linalg.norm(a - b, axis=1) / sw
    mouth = (p[:, B[9]] + p[:, B[10]]) / 2
    def elbow(sh, el, wr):
        u, v = sh - el, wr - el
        c = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    f = face[..., :2].astype(np.float64).copy(); f[..., 0] *= ASPECT
    le, re = f[:, FACE_IDS.index(33)], f[:, FACE_IDS.index(263)]
    roll = np.degrees(np.arctan2(re[:, 1] - le[:, 1], re[:, 0] - le[:, 0]))
    roll = (roll + 90) % 180 - 90
    out = {
        "right_wrist_to_right_ear": d(p[:, B[16]], p[:, B[8]]), "left_wrist_to_left_ear": d(p[:, B[15]], p[:, B[7]]),
        "right_wrist_to_mouth": d(p[:, B[16]], mouth), "left_wrist_to_mouth": d(p[:, B[15]], mouth),
        "right_wrist_below_shoulders": (p[:, B[16], 1] - mid[:, 1]) / sw, "left_wrist_below_shoulders": (p[:, B[15], 1] - mid[:, 1]) / sw,
        "right_wrist_horizontal": (p[:, B[16], 0] - mid[:, 0]) / sw, "left_wrist_horizontal": (p[:, B[15], 0] - mid[:, 0]) / sw,
        "right_elbow_angle": elbow(rs, p[:, B[14]], p[:, B[16]]), "left_elbow_angle": elbow(ls, p[:, B[13]], p[:, B[15]]),
        "head_horizontal": (p[:, B[0], 0] - mid[:, 0]) / sw, "head_height": (mid[:, 1] - p[:, B[0], 1]) / sw, "head_roll": roll,
    }
    return pd.DataFrame(out)

def group_attribution(model, x: np.ndarray, ref: np.ndarray, target: int, contrast: int, groups: dict) -> dict:
    """Exact decomposition of [logit_target - logit_contrast](x) - (same)(ref) for the portable linear model.
    Returns per group: contribution of observed values and of missing-detection indicators."""
    def z(v):
        miss = np.isnan(v); filled = np.where(miss, model.medians, v)
        return (np.concatenate([filled, miss[model.indicator_cols].astype(float)]) - model.mean) / model.scale
    ti, ci = list(model.classes).index(target), list(model.classes).index(contrast)
    w = model.coef[ti] - model.coef[ci]; contrib = w * (z(x) - z(ref))
    d = len(x); out = {}
    ind_of = {int(c): d + k for k, c in enumerate(model.indicator_cols)}
    for g, cols in groups.items():
        obs = float(contrib[list(cols)].sum()); mis = float(sum(contrib[ind_of[c]] for c in cols if c in ind_of))
        out[g] = {"observed": obs, "missingness": mis}
    out["_check_total"] = float(contrib.sum())
    return out

def group_attribution_shapley(model, x: np.ndarray, ref: np.ndarray, target: int, contrast: int, groups: dict) -> dict:
    """Exact group Shapley values of the margin logit_target - logit_contrast for any model, with groups as players and
    the reference as the baseline. Only observed (finite) values are players; missing values stay missing in every
    coalition. 'missingness' is the leave-one-out effect of the group's missing detections: margin(x) minus margin with
    the group's missing values set to the reference (detected). For the linear model both equal group_attribution()."""
    names = list(groups); n = len(names); obs = [np.asarray(groups[g])[np.isfinite(x[groups[g]])] for g in names]
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    rows = np.repeat(x[None, :], 2 ** n, axis=0)
    for j in range(n):
        rows[np.ix_(~masks[:, j], obs[j])] = ref[obs[j]]
    lg = model.logits(rows); m = lg[:, target] - lg[:, contrast]
    from math import factorial
    size = masks.sum(1); w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    out = {}
    for j, g in enumerate(names):
        without = np.flatnonzero(~masks[:, j]); with_ = without + (1 << j)
        out[g] = {"observed": float((w[size[without]] * (m[with_] - m[without])).sum())}
    full = m[-1]; loo = []
    for g in names:
        cols = np.asarray(groups[g]); miss = cols[~np.isfinite(x[cols])]; xr = x.copy(); xr[miss] = ref[miss]; loo.append(xr)
    lg2 = model.logits(np.stack(loo)); m2 = lg2[:, target] - lg2[:, contrast]
    for j, g in enumerate(names):
        out[g]["missingness"] = float(full - m2[j])
    out["_check_total"] = float(sum(out[g]["observed"] for g in names) - (m[-1] - m[0]))
    return out

def attribution(model, x, ref, target, contrast, groups) -> dict:
    return group_attribution(model, x, ref, target, contrast, groups) if hasattr(model, "coef") else group_attribution_shapley(model, x, ref, target, contrast, groups)

def describe_value(v, train_vals) -> float:
    t = train_vals[np.isfinite(train_vals)]
    return float((t < v).mean() * 100) if np.isfinite(v) and len(t) else float("nan")

def evidence_from_x(x, pred_row, quality_row, model, groups, pred_train_by_class, ref_row, train_pred_df, detection_cols=None) -> dict:
    """Evidence for any keypoint vector x (a real image or a probe). pred_row: predicate values for x (mapping)."""
    p = model.proba(x[None])[0]; order = np.argsort(-p); yh, y2 = int(order[0]), int(order[1])
    att = attribution(model, x, ref_row, yh, y2, groups)
    det = {k: bool(quality_row[j] > 0.5) for j, k in enumerate(DETECTION)}
    gl = []
    for k, g in enumerate(groups):
        cols = (detection_cols or groups)[g]; frac = float(np.isfinite(x[cols]).mean())
        gl.append({"id": f"G{k+1}", "group": g, "description": GROUP_DESCRIPTIONS.get(g, g), "detected_fraction": round(frac, 2),
                   "contribution_to_prediction_vs_runner_up": round(att[g]["observed"], 3),
                   "contribution_from_missing_detections": round(att[g]["missingness"], 3)})
    pl = []
    for k, (name, (g, unit, desc)) in enumerate(PREDICATES.items()):
        v = float(pred_row[name])
        if not np.isfinite(v):
            pl.append({"id": f"P{k+1}", "name": name, "group": g, "available": False, "description": desc}); continue
        pl.append({"id": f"P{k+1}", "name": name, "group": g, "available": True, "description": desc, "value": round(v, 2), "unit": unit,
                   "percentile_among_training_images": round(describe_value(v, train_pred_df[name].to_numpy()), 1),
                   "typical_value_for_predicted_class": round(float(pred_train_by_class.loc[yh, name]), 2),
                   "typical_value_for_runner_up_class": round(float(pred_train_by_class.loc[y2, name]), 2)})
    return {"prediction": {"class_id": yh, "name": CLASS_NAMES[yh], "probability": round(float(p[yh]), 3)},
            "runner_up": {"class_id": y2, "name": CLASS_NAMES[y2], "probability": round(float(p[y2]), 3)},
            "detection": det, "groups": gl, "predicates": pl, "_attribution_check": att["_check_total"]}

def build_evidence(i, fold, sf, model, groups, pred_df, pred_train_by_class, ref_row, train_pred_df, quality_row, detection_cols=None):
    ev = evidence_from_x(sf.x[i], pred_df.loc[i], quality_row, model, groups, pred_train_by_class, ref_row, train_pred_df, detection_cols)
    return {"sample_index": int(i), "image": sf.meta.relative_path[i], "driver": sf.meta.subject_id[i], "fold": int(fold), "true_class": int(sf.y[i]), **ev}
