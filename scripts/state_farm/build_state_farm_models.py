#!/usr/bin/env python3
"""Fit the primary keypoint logistic model per driver-disjoint fold and save it as portable arrays.
Resumable: skips folds already saved. Usage: build_state_farm_models.py --out results/<dir> [--folds 0 1]"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ivge.state_farm import load
from ivge.linear import PortableLogReg

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--folds", type=int, nargs="*")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); sf = load()
    for fold in sorted(sf.folds.fold.unique()):
        if (a.folds is not None and fold not in a.folds) or (a.out / f"logreg_fold_{fold}.npz").exists():
            continue
        tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold); te = np.flatnonzero(sf.folds.fold.to_numpy() == fold)
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()),
                         ("classifier", LogisticRegression(C=1, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=20261101 + fold))])
        pipe.fit(sf.x[tr], sf.y[tr]); m = PortableLogReg.from_pipeline(pipe)
        p_sk = np.zeros((len(te), 10)); p_sk[:, pipe.named_steps["classifier"].classes_] = pipe.predict_proba(sf.x[te]); p_pt = m.proba(sf.x[te])
        info = {"fold": int(fold), "max_abs_diff_portable_vs_sklearn": float(np.abs(p_sk - p_pt).max()),
                "macro_f1": float(f1_score(sf.y[te], p_pt.argmax(1), average="macro", labels=list(range(10))))}
        m.save(a.out / f"logreg_fold_{fold}.npz"); (a.out / f"logreg_fold_{fold}.json").write_text(json.dumps(info, indent=2)); print(info, flush=True)
    (a.out / "feature_names.json").write_text(json.dumps(sf.names))

if __name__ == "__main__":
    main()
