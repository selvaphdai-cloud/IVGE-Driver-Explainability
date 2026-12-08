#!/usr/bin/env python3
"""Planted-reliance validation. For each body-part group G, fit a model on fold-0 training drivers where every
feature outside G is row-permuted, so the model can only learn from G. Then test 'G supports the prediction'
claims on held-out drivers: claims about the planted group should be verified, claims about other groups rejected.
Resumable: --stage fit fits missing planted models; --stage eval evaluates."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ivge.state_farm import load, body_part_groups, get_groups
from ivge.linear import PortableLogReg, PortableMLP
from ivge.verify import Verifier, asdict

FOLD = 0
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--stage", choices=["fit", "eval", "summarize"], required=True)
    ap.add_argument("--groups", nargs="*"); ap.add_argument("--n-test", type=int, default=600); ap.add_argument("--group-set", choices=["v1", "v2", "v3"], default="v3"); ap.add_argument("--eval-tag", default="eval_v2_matched_null")
    ap.add_argument("--kind", choices=["logreg", "mlp"], default="logreg")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    sf = load()
    if a.group_set == "v1":
        groups = body_part_groups(sf.names, hand_label_for_right="right", hand_label_for_left="left"); detc = None
    else:
        groups, detc = get_groups(sf.names, a.group_set)
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != FOLD); te = np.flatnonzero(sf.folds.fold.to_numpy() == FOLD)
    rng = np.random.default_rng(20261128)
    if a.stage == "fit":
        for k, (g, cols) in enumerate(groups.items()):
            if (a.groups and g not in a.groups) or (a.out / f"planted_{g}.npz").exists():
                continue
            g_rng = np.random.default_rng(20261128 + k)  # fixed seed per group so resumed fits are identical to one run
            outside = np.setdiff1d(np.arange(sf.x.shape[1]), cols)
            xtr = sf.x[tr].copy(); xtr[:, outside] = xtr[g_rng.permutation(len(tr))][:, outside]
            if a.kind == "logreg":
                clf = LogisticRegression(C=1, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=0)
            else:
                from sklearn.neural_network import MLPClassifier
                clf = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=256, max_iter=60, early_stopping=True, n_iter_no_change=8, random_state=0)
            pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()), ("classifier", clf)])
            pipe.fit(xtr, sf.y[tr]); (PortableLogReg if a.kind == "logreg" else PortableMLP).from_pipeline(pipe).save(a.out / f"planted_{g}.npz"); print("fitted", g, flush=True)
        return
    sel = np.sort(rng.choice(te, size=min(a.n_test, len(te)), replace=False)); rows = []
    ev = a.out / a.eval_tag; ev.mkdir(exist_ok=True)
    if a.stage == "summarize":
        df = pd.concat([pd.read_csv(ev / f"claims_planted_{g}.csv") for g in groups]); return summarize(df, ev, groups)
    for g_planted in groups:
        if (a.groups and g_planted not in a.groups) or (ev / f"claims_planted_{g_planted}.csv").exists():
            continue
        rows = []
        model = (PortableLogReg if a.kind == "logreg" else PortableMLP).load(a.out / f"planted_{g_planted}.npz")
        ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=1, detection_cols=detc)
        p = model.proba(sf.x[sel]); order = np.argsort(-p, 1)
        for i, idx in enumerate(sel):
            for g_claim in groups:
                r = ver.test(sf.x[idx], g_claim, int(order[i, 0]), int(order[i, 1]))
                rows.append({"planted": g_planted, "sample_index": int(idx), **asdict(r)})
        pd.DataFrame(rows).to_csv(ev / f"claims_planted_{g_planted}.csv", index=False); print("evaluated", g_planted, flush=True)

def summarize(df, ev, groups):
    df.to_csv(ev / "planted_claims.csv", index=False)
    print(df.groupby("group").status.value_counts(normalize=True).unstack().round(3).to_string())
    d = df[~df.status.isin(["undetected", "no_null"])]
    acc = d.assign(v=d.status.eq("verified")).pivot_table(index="planted", columns="group", values="v", aggfunc="mean")
    n = d.pivot_table(index="planted", columns="group", values="effect", aggfunc="count")
    acc.to_csv(ev / "acceptance_matrix.csv"); n.to_csv(ev / "acceptance_counts.csv")
    diag = np.diag(acc.loc[list(groups), list(groups)].to_numpy()); off = acc.loc[list(groups), list(groups)].to_numpy()[~np.eye(len(groups), dtype=bool)]
    summ = {"true_acceptance_mean": float(diag.mean()), "false_acceptance_mean": float(off.mean()), "false_acceptance_max": float(off.max()),
            "median_null_displacement_ratio": float(df.null_displacement_ratio.median()),
            "no_null_rate_by_group": df.groupby("group").status.apply(lambda s: float((s == "no_null").mean())).to_dict()}
    (ev / "summary.json").write_text(json.dumps(summ, indent=2)); print(summ)
    print(acc.round(3).to_string()); print(n.to_string())

if __name__ == "__main__":
    main()
