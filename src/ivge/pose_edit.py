"""Edit primitives for generated probes. Edits act on the raw MediaPipe keypoints of one image, in
aspect-corrected image space, and keep 2D bone lengths: arms are re-posed with two-link inverse kinematics
(upper arm and forearm lengths unchanged), hands and finger points move rigidly with the wrist, and the head
moves rigidly. Targets are class-typical positions relative to the shoulders, taken from training drivers only."""
from __future__ import annotations
import numpy as np
from .state_farm import BODY_IDS

ASPECT = 640 / 480
VIS = 0.3
B = {k: BODY_IDS.index(k) for k in BODY_IDS}
ARM = {"right": dict(S=12, E=14, W=16, F=(18, 20, 22)), "left": dict(S=11, E=13, W=15, F=(17, 19, 21))}
HEAD = (0, 7, 8, 9, 10)

def _px(xy): return xy * np.array([ASPECT, 1.0])
def _norm(xy): return xy / np.array([ASPECT, 1.0])

def torso_frame(body_i):
    ls, rs = _px(body_i[B[11], :2]), _px(body_i[B[12], :2])
    ok = body_i[B[11], 3] >= VIS and body_i[B[12], 3] >= VIS
    mid = (ls + rs) / 2; sw = float(np.linalg.norm(ls - rs))
    return ok and sw > 1e-4, mid, sw

def class_targets(body, y, idx):
    """Median position of every pose point relative to the shoulder midpoint, in shoulder widths, per class."""
    out = {}
    rel = np.full((len(idx), len(BODY_IDS), 2), np.nan)
    for r, i in enumerate(idx):
        ok, mid, sw = torso_frame(body[i])
        if not ok: continue
        p = _px(body[i, :, :2]); v = body[i, :, 3] >= VIS
        rel[r, v] = (p[v] - mid) / sw
    for c in np.unique(y[idx]):
        out[int(c)] = np.nanmedian(rel[y[idx] == c], axis=0)
    return out

def _ik(S, T, a, b, E_old):
    d = np.linalg.norm(T - S); reached = True
    if d > 0.98 * (a + b): T = S + (T - S) * 0.98 * (a + b) / d; d = 0.98 * (a + b); reached = False
    if d < abs(a - b) * 1.02 + 1e-9: T = S + (T - S) / max(d, 1e-9) * (abs(a - b) * 1.02 + 1e-6); d = np.linalg.norm(T - S); reached = False
    u = (T - S) / d; x = (a * a - b * b + d * d) / (2 * d); h = np.sqrt(max(a * a - x * x, 0.0))
    perp = np.array([-u[1], u[0]]); cands = [S + u * x + perp * h, S + u * x - perp * h]
    E = min(cands, key=lambda e: np.linalg.norm(e - E_old)); return E, T, reached

def move_arm(body_i, hands_i, side, target_rel):
    """Return edited copies (body, hands) and info, or None if the arm or shoulders are not visible."""
    ok, mid, sw = torso_frame(body_i); k = ARM[side]
    if not ok or any(body_i[B[j], 3] < VIS for j in (k["S"], k["E"], k["W"])) or not np.all(np.isfinite(target_rel[B[k["W"]]])):
        return None
    body, hands = body_i.copy(), hands_i.copy()
    S, E, W = (_px(body[B[j], :2]) for j in (k["S"], k["E"], k["W"]))
    a, b = np.linalg.norm(E - S), np.linalg.norm(W - E)
    T = mid + sw * target_rel[B[k["W"]]]
    E_new, W_new, reached = _ik(S, T, a, b, E)
    dW = W_new - W
    body[B[k["E"]], :2] = _norm(E_new); body[B[k["W"]], :2] = _norm(W_new)
    for f in k["F"]: body[B[f], :2] = _norm(_px(body[B[f], :2]) + dW)
    moved_hand = None
    for h in (0, 1):
        if np.isfinite(hands[h, 0, 0]):
            if np.linalg.norm(_px(hands[h, 0, :2]) - W) < 0.6 * sw:
                hands[h, :, :2] = _norm(_px(hands[h, :, :2]) + dW); moved_hand = ("left", "right")[h]
    info = {"edit": f"move_{side}_arm", "target_reached": bool(reached), "wrist_shift_shoulder_widths": float(np.linalg.norm(dW) / sw),
            "upper_arm_change": float(abs(np.linalg.norm(E_new - S) - a) / a), "forearm_change": float(abs(np.linalg.norm(W_new - E_new) - b) / b),
            "moved_hand_label": moved_hand}
    return body, hands, info

def move_head(body_i, face_i, target_rel, max_shift=0.6):
    ok, mid, sw = torso_frame(body_i)
    if not ok or body_i[B[0], 3] < VIS or not np.all(np.isfinite(target_rel[B[0]])):
        return None
    body, face = body_i.copy(), face_i.copy()
    nose = _px(body[B[0], :2]); d = mid + sw * target_rel[B[0]] - nose
    n = np.linalg.norm(d) / sw
    if n > max_shift: d = d * max_shift / n
    for j in HEAD: body[B[j], :2] = _norm(_px(body[B[j], :2]) + d)
    if np.isfinite(face[0, 0]): face[:, :2] = _norm(_px(face[:, :2]) + d)
    return body, face, {"edit": "move_head", "head_shift_shoulder_widths": float(np.linalg.norm(d) / sw), "capped": bool(n > max_shift)}
