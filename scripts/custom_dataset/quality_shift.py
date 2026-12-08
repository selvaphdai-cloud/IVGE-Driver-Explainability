#!/usr/bin/env python3
"""Why does the image-quality group drive so many MLP decisions on Custom Collected Dataset? (1) How far the Custom Collected Dataset's image statistics and detection
flags lie from the State Farm training distribution (median robust z-score; share of frames outside the training 1st-99th
percentile range). (2) For Custom Collected Dataset decisions where the quality group was key, the model-check effect of moving only the three
image statistics (brightness, contrast, blur) versus only the four detection flags to the runner-up's typical values."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.state_farm import load as load_sf, get_groups
from ivge.linear import load_model
from ivge.verify import Verifier
from recognition_transfer import MODELS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checks", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    sf = load_sf(); am = amrita.load("harmonised"); groups, detc = get_groups(sf.names, "v3"); res = {}
    stats = ["brightness", "contrast", "blur_log"]; flags = ["pose_detected", "face_detected", "left_hand_detected", "right_hand_detected"]
    ci = {n: sf.names.index(n) for n in stats + flags}; rows = []
    for n in stats:
        t = sf.x[:, ci[n]]; v = am.x[am.driver, ci[n]]; med = np.median(t); iqr = np.subtract(*np.percentile(t, [75, 25]))
        lo, hi = np.percentile(t, [1, 99])
        rows.append({"feature": n, "state_farm_median": med, "amrita_median": float(np.median(v)), "amrita_median_robust_z": float((np.median(v) - med) / (iqr / 1.349)),
                     "amrita_outside_sf_1_99": float(((v < lo) | (v > hi)).mean())})
    for n in flags:
        rows.append({"feature": n, "state_farm_rate": float(sf.x[:, ci[n]].mean()), "amrita_rate": float(am.x[am.driver, ci[n]].mean())})
    pd.DataFrame(rows).to_csv(a.out / "image_statistics_shift.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
    C = pd.concat([pd.read_csv(f) for f in sorted(a.checks.glob("checks_amrita_mlp_fold*.csv"))])
    K = C[(C.group == "image_quality_flags") & (C.tier == "key")]; out = []
    for fold in range(5):
        model = load_model(MODELS["mlp"], fold); tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
        ver = Verifier(model, sf.x[tr], sf.y[tr], {"image_statistics": [ci[n] for n in stats], "detection_flags": [ci[n] for n in flags], **groups}, n_null=50, seed=11, detection_cols=None)
        for _, r in K[K.fold == fold].iterrows():
            x = am.x[int(r.sample_index)]
            for g in ("image_statistics", "detection_flags"):
                b = np.repeat(x[None], 2, 0); cols = ver.groups[g]; b[1, cols] = ver.ref[f"class_{int(r.runner_up)}"][cols]
                m = ver._margin(model.proba(b), int(r.pred), int(r.runner_up)); out.append({"fold": fold, "sample_index": int(r.sample_index), "part": g, "effect": float(m[0] - m[1]), "group_effect": r.effect})
    O = pd.DataFrame(out); O.to_csv(a.out / "quality_split_effects.csv", index=False)
    piv = O.pivot_table(index=["fold", "sample_index"], columns="part", values="effect")
    res = {"mlp_amrita_decisions_quality_key": int(len(K)), "median_effect_image_statistics": float(piv.image_statistics.median()), "median_effect_detection_flags": float(piv.detection_flags.median()),
           "share_image_statistics_effect_ge_0.2": float((piv.image_statistics >= 0.2).mean()), "share_detection_flags_effect_ge_0.2": float((piv.detection_flags >= 0.2).mean()),
           "share_image_statistics_larger": float((piv.image_statistics > piv.detection_flags).mean())}
    (a.out / "summary.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
