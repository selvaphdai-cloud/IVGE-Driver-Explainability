#!/usr/bin/env python3
"""Drive&Act classifiers on windowed pose features, per official split: logistic regression and MLP (same pipelines as State
Farm), trained on the split's training participants. Reports mean per-class accuracy (the official Drive&Act metric) and
macro-F1 on validation and test participants. Saves portable arrays. Usage: build_dna_models.py --out DIR [--splits 0 1 2]"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ivge.linear import PortableLogReg, PortableMLP

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--splits", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--kinds", nargs="*", default=["logreg", "mlp"]); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    P = ROOT / (ROOT / "logs/current_dna_prepared.txt").read_text().strip()
    X = np.load(P / "features.npz")["x"]; M = pd.read_csv(P / "meta.csv"); y = M.y.to_numpy(); K = int(y.max()) + 1
    for s in a.splits:
        for kind in a.kinds:
            f = a.out / f"{kind}_split{s}.npz"
            if f.exists(): continue
            tr = np.flatnonzero(M[f"split{s}"] == "train"); t0 = time.time()
            clf = (LogisticRegression(C=1, class_weight="balanced", max_iter=2000, random_state=20261202 + s) if kind == "logreg" else
                   MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=256, max_iter=80, early_stopping=True, n_iter_no_change=8, random_state=20261202 + s))
            pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()), ("classifier", clf)])
            pipe.fit(X[tr], y[tr]); m = (PortableLogReg if kind == "logreg" else PortableMLP).from_pipeline(pipe); m.n_classes = K
            info = {"split": s, "kind": kind, "fit_seconds": round(time.time() - t0, 1), "train_chunks": int(len(tr))}
            for part in ("val", "test"):
                idx = np.flatnonzero(M[f"split{s}"] == part); yh = m.proba(X[idx]).argmax(1)
                info[f"{part}_mean_per_class_accuracy"] = round(float(balanced_accuracy_score(y[idx], yh)), 4)
                info[f"{part}_macro_f1"] = round(float(f1_score(y[idx], yh, average="macro", labels=np.unique(y[idx]))), 4)
                info[f"{part}_accuracy"] = round(float((yh == y[idx]).mean()), 4)
            p_sk = pipe.predict_proba(X[idx]); info["max_abs_diff_portable_vs_sklearn"] = float(np.abs(p_sk - m.proba(X[idx])[:, pipe.named_steps["classifier"].classes_]).max())
            m.save(f); (a.out / f"{kind}_split{s}.json").write_text(json.dumps(info, indent=2)); print(info, flush=True)

if __name__ == "__main__":
    main()
