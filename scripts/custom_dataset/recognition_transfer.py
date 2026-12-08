#!/usr/bin/env python3
"""State Farm models (stage 2, five driver-disjoint folds, logistic regression and MLP) applied unchanged to the Custom Collected Dataset
frames. Reports accuracy, balanced accuracy and macro-F1 over the classes present in Custom Collected Dataset (c5 has no frames), for
both aspect variants and with or without the passenger frames. Writes predictions.csv, metrics.csv, summary.json."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.linear import load_model
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

MODELS = {"logreg": pointer("current_models_out"), "mlp": pointer("current_mlp_models_out")}  # State Farm fold models

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    preds, mets = [], []
    for aspect in ("harmonised", "as_extracted"):
        am = amrita.load(aspect); labels = sorted(set(am.y))
        for kind, M in MODELS.items():
            for fold in range(5):
                m = load_model(M, fold); p = m.proba(am.x); yh = p.argmax(1)
                preds.append(pd.DataFrame({"aspect": aspect, "clf": kind, "fold": fold, "sample_index": np.arange(len(am.y)), "video": am.video,
                                           "driver_detected": am.driver, "true": am.y, "pred": yh, "p_pred": p.max(1)}))
                for subset, sel in (("all_frames", np.ones(len(am.y), bool)), ("driver_frames", am.driver)):
                    mets.append({"aspect": aspect, "clf": kind, "fold": fold, "subset": subset, "n": int(sel.sum()),
                                 "accuracy": accuracy_score(am.y[sel], yh[sel]), "balanced_accuracy": balanced_accuracy_score(am.y[sel], yh[sel]),
                                 "macro_f1_present_classes": f1_score(am.y[sel], yh[sel], average="macro", labels=labels, zero_division=0)})
    P = pd.concat(preds); M_ = pd.DataFrame(mets); P.to_csv(a.out / "predictions.csv", index=False); M_.to_csv(a.out / "metrics.csv", index=False)
    S = M_.groupby(["aspect", "subset", "clf"])[["accuracy", "balanced_accuracy", "macro_f1_present_classes"]].agg(["mean", "std"]).round(3)
    S.to_csv(a.out / "summary_by_variant.csv"); print(S.to_string())
    d = P[(P.aspect == "harmonised") & P.driver_detected]
    dist = d.groupby("clf").pred.value_counts(normalize=True).unstack().round(3); dist.to_csv(a.out / "predicted_class_distribution.csv"); print(dist.to_string())
    cm = d.groupby(["clf", "true"]).pred.value_counts(normalize=True).unstack().fillna(0).round(3); cm.to_csv(a.out / "confusion_row_normalised.csv")
    chance = {"macro_f1_uniform_guess": None}
    (a.out / "summary.json").write_text(json.dumps({"frames": int(len(am.y)), "driver_frames": int(am.driver.sum()), "passenger_frames": int((~am.driver).sum()),
        "passenger_frames_by_video": pd.Series(am.video[~am.driver]).value_counts().to_dict(), "classes_present": [int(c) for c in labels]}, indent=2))

if __name__ == "__main__":
    main()
