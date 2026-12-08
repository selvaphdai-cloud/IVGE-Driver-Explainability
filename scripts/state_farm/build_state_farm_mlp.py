#!/usr/bin/env python3
"""Second, non-linear classifier: an MLP on the same 285 keypoint features, per driver-disjoint fold, saved as
portable arrays. For a linear model an intervention effect equals the attribution, so explanation checks need a
non-linear model to be informative. Resumable. Usage: build_state_farm_mlp.py --out results/<dir> [--folds 0]"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ivge.state_farm import load
from ivge.linear import PortableMLP

HIDDEN = (256, 128)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--folds", type=int, nargs="*")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); sf = load()
    for fold in sorted(sf.folds.fold.unique()):
        if (a.folds is not None and fold not in a.folds) or (a.out / f"mlp_fold_{fold}.npz").exists():
            continue
        tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold); te = np.flatnonzero(sf.folds.fold.to_numpy() == fold); t0 = time.time()
        clf = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu", alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                            max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=8, random_state=20261101 + fold)
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()), ("classifier", clf)])
        pipe.fit(sf.x[tr], sf.y[tr]); m = PortableMLP.from_pipeline(pipe)
        p_sk = np.zeros((len(te), 10)); p_sk[:, clf.classes_] = pipe.predict_proba(sf.x[te]); p_pt = m.proba(sf.x[te]); yh = p_pt.argmax(1)
        info = {"fold": int(fold), "hidden": HIDDEN, "epochs": int(clf.n_iter_), "fit_seconds": round(time.time() - t0, 1),
                "max_abs_diff_portable_vs_sklearn": float(np.abs(p_sk - p_pt).max()),
                "accuracy": float(accuracy_score(sf.y[te], yh)), "macro_f1": float(f1_score(sf.y[te], yh, average="macro", labels=list(range(10))))}
        m.save(a.out / f"mlp_fold_{fold}.npz"); (a.out / f"mlp_fold_{fold}.json").write_text(json.dumps(info, indent=2)); print(info, flush=True)
    (a.out / "feature_names.json").write_text(json.dumps(sf.names))

if __name__ == "__main__":
    main()
