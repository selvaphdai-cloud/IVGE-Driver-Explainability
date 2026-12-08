"""Version-independent copy of a fitted scikit-learn imputer + scaler + logistic-regression pipeline.
Stores only arrays, so models move between scikit-learn versions (tested with 1.7 and 1.9)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

class PortableLogReg:
    def __init__(self, medians, indicator_cols, mean, scale, coef, intercept, classes, n_classes=None):
        self.medians = np.asarray(medians, np.float64); self.indicator_cols = np.asarray(indicator_cols, np.int64)
        self.mean = np.asarray(mean, np.float64); self.scale = np.asarray(scale, np.float64)
        self.coef = np.asarray(coef, np.float64); self.intercept = np.asarray(intercept, np.float64)
        self.classes = np.asarray(classes, np.int64); self.n_classes = int(n_classes) if n_classes is not None else max(10, int(self.classes.max()) + 1)

    @classmethod
    def from_pipeline(cls, pipe):
        imp, sc, clf = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["classifier"]
        ind = imp.indicator_.features_ if imp.indicator_ is not None else np.array([], np.int64)
        return cls(imp.statistics_, ind, sc.mean_, sc.scale_, clf.coef_, clf.intercept_, clf.classes_)

    def save(self, path: Path):
        np.savez_compressed(path, medians=self.medians, indicator_cols=self.indicator_cols, mean=self.mean, scale=self.scale,
                            coef=self.coef, intercept=self.intercept, classes=self.classes, n_classes=self.n_classes)

    @classmethod
    def load(cls, path: Path):
        d = np.load(path)
        return cls(d["medians"], d["indicator_cols"], d["mean"], d["scale"], d["coef"], d["intercept"], d["classes"], d["n_classes"] if "n_classes" in d else None)

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64); miss = np.isnan(x)
        filled = np.where(miss, self.medians, x)
        z = np.concatenate([filled, miss[:, self.indicator_cols].astype(np.float64)], axis=1)
        z = (z - self.mean) / self.scale
        out = np.full((len(x), self.n_classes), -np.inf); out[:, self.classes] = z @ self.coef.T + self.intercept
        return out

    def proba(self, x: np.ndarray) -> np.ndarray:
        l = self.logits(x); l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)


class PortableMLP:
    """Version-independent copy of imputer + scaler + scikit-learn MLPClassifier (ReLU hidden layers, softmax output)."""
    def __init__(self, medians, indicator_cols, mean, scale, weights, biases, classes, n_classes=None):
        self.medians = np.asarray(medians, np.float64); self.indicator_cols = np.asarray(indicator_cols, np.int64)
        self.mean = np.asarray(mean, np.float64); self.scale = np.asarray(scale, np.float64)
        self.weights = [np.asarray(w, np.float64) for w in weights]; self.biases = [np.asarray(b, np.float64) for b in biases]
        self.classes = np.asarray(classes, np.int64); self.n_classes = int(n_classes) if n_classes is not None else max(10, int(self.classes.max()) + 1)

    @classmethod
    def from_pipeline(cls, pipe):
        imp, sc, clf = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["classifier"]
        assert clf.activation == "relu" and clf.out_activation_ == "softmax"
        ind = imp.indicator_.features_ if imp.indicator_ is not None else np.array([], np.int64)
        return cls(imp.statistics_, ind, sc.mean_, sc.scale_, clf.coefs_, clf.intercepts_, clf.classes_)

    def save(self, path: Path):
        arrs = {f"W{k}": w for k, w in enumerate(self.weights)} | {f"b{k}": b for k, b in enumerate(self.biases)}
        np.savez_compressed(path, kind="mlp", n_layers=len(self.weights), medians=self.medians, indicator_cols=self.indicator_cols,
                            mean=self.mean, scale=self.scale, classes=self.classes, n_classes=self.n_classes, **arrs)

    @classmethod
    def load(cls, path: Path):
        d = np.load(path); n = int(d["n_layers"])
        return cls(d["medians"], d["indicator_cols"], d["mean"], d["scale"], [d[f"W{k}"] for k in range(n)], [d[f"b{k}"] for k in range(n)], d["classes"],
                   d["n_classes"] if "n_classes" in d else None)

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64); miss = np.isnan(x)
        h = np.concatenate([np.where(miss, self.medians, x), miss[:, self.indicator_cols].astype(np.float64)], axis=1)
        h = (h - self.mean) / self.scale
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if k < len(self.weights) - 1: h = np.maximum(h, 0.0)
        out = np.full((len(x), self.n_classes), -np.inf); out[:, self.classes] = h
        return out

    def proba(self, x: np.ndarray) -> np.ndarray:
        l = self.logits(x); l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)


def load_model(models_dir: Path, fold: int):
    """Load the fold model from a models directory holding either logreg_fold_k.npz or mlp_fold_k.npz."""
    models_dir = Path(models_dir)
    if (models_dir / f"mlp_fold_{fold}.npz").exists():
        return PortableMLP.load(models_dir / f"mlp_fold_{fold}.npz")
    return PortableLogReg.load(models_dir / f"logreg_fold_{fold}.npz")
