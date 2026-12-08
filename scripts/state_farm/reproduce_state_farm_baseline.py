#!/usr/bin/env python3
"""Refit the KG-NAR State Farm keypoint baseline from saved arrays and compare with its saved
out-of-fold predictions. Reads the release folder; writes only to results/<timestamp>_reproduce_state_farm/."""
from __future__ import annotations
import argparse, json, sys, time, platform
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); from ivge.paths import PATHS
from ivge.feature_utils import flatten_features  # identical to the KG-NAR repository copy

SEED = 20261101
GROUPS = ("body", "face", "hands", "quality")

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=None); ap.add_argument("--folds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    out = args.out or ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_reproduce_state_farm"
    out.mkdir(parents=True, exist_ok=args.out is not None)
    feats = PATHS.state_farm_features
    meta = pd.read_csv(feats / "metadata.csv", dtype=str, keep_default_na=False)
    arrays = {n: np.load(feats / f"{n}.npy") for n in ("body", "face", "hands", "quality")}
    x, names = flatten_features(arrays["body"], arrays["face"], arrays["hands"], arrays["quality"],
                                normalization="torso", visibility_threshold=0.3, groups=GROUPS)
    y = meta.class_label.str.extract(r"c(\d+)", expand=False).astype(int).to_numpy()
    folds = pd.read_csv(PATHS.state_farm_folds)
    assert (folds.sample_index.to_numpy() == np.arange(len(y))).all()
    rows, agree_rows = [], []
    for fold in sorted(folds.fold.unique()):
        if (args.folds is not None and fold not in args.folds) or (out / f"fold_{fold}.json").exists():
            continue
        te = folds.index[folds.fold == fold].to_numpy(); tr = folds.index[folds.fold != fold].to_numpy()
        model = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()),
                          ("classifier", LogisticRegression(C=1, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=SEED + fold))])
        t0 = time.perf_counter(); model.fit(x[tr], y[tr]); fit_s = time.perf_counter() - t0
        p = np.zeros((len(te), 10)); p[:, model.named_steps["classifier"].classes_.astype(int)] = model.predict_proba(x[te])
        pred = p.argmax(1)
        saved = pd.read_csv(PATHS.kgnar_benchmark_results / "predictions" / f"keypoint_all_torso_v03__fold_{fold}.csv")
        saved = saved.set_index("sample_index").loc[te]
        sp = saved[[f"p_c{i}" for i in range(10)]].to_numpy()
        rows.append({"fold": int(fold), "test_count": len(te), "test_drivers": len(set(folds.subject_id[te])),
                     "macro_f1": f1_score(y[te], pred, average="macro", labels=list(range(10)), zero_division=0),
                     "accuracy": accuracy_score(y[te], pred), "fit_seconds": fit_s,
                     "optimizer_iterations": int(np.max(model.named_steps["classifier"].n_iter_))})
        agree_rows.append({"fold": int(fold), "prediction_agreement": float((pred == saved.predicted_class_id.to_numpy()).mean()),
                           "max_abs_probability_difference": float(np.abs(p - sp).max()),
                           "mean_abs_probability_difference": float(np.abs(p - sp).mean())})
        pd.DataFrame({"sample_index": te, "true_class_id": y[te], "predicted_class_id": pred, **{f"p_c{i}": p[:, i] for i in range(10)}}).to_csv(out / f"oof_predictions_fold_{fold}.csv", index=False)
        (out / f"fold_{fold}.json").write_text(json.dumps({**rows[-1], **agree_rows[-1]}, indent=2))
        print(rows[-1], agree_rows[-1], flush=True)
    done = [json.loads((out / f"fold_{k}.json").read_text()) for k in sorted(folds.fold.unique()) if (out / f"fold_{k}.json").exists()]
    if len(done) < folds.fold.nunique():
        print(f"{len(done)} of {folds.fold.nunique()} folds done; rerun with --out {out}"); return 0
    m = pd.DataFrame(done)[[k for k in rows[0]] if rows else ["fold","test_count","test_drivers","macro_f1","accuracy","fit_seconds","optimizer_iterations"]]
    a = pd.DataFrame(done)[["fold","prediction_agreement","max_abs_probability_difference","mean_abs_probability_difference"]]
    m.to_csv(out / "fold_metrics.csv", index=False); a.to_csv(out / "agreement_with_saved_predictions.csv", index=False)
    summary = {"macro_f1_mean": float(m.macro_f1.mean()), "macro_f1_sd": float(m.macro_f1.std(ddof=1)),
               "reported_in_release": {"macro_f1_mean": 0.633389, "macro_f1_sd": 0.022144},
               "prediction_agreement_mean": float(a.prediction_agreement.mean()), "feature_count": int(x.shape[1]),
               "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
               "release_environment_note": "release used scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1 (EXPERIMENT_CONTEXT.md)"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
