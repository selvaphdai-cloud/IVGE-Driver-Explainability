#!/usr/bin/env python3
"""Conformal cause sets on flipped probes (known cause = edited part), leave-one-fold-out.
For each flipped probe (prediction moved from A to B) every body-part group gets three scores:
  interv  : verifier effect, i.e. drop in the B-vs-A log-probability margin when the group is moved to the typical pose of class A
  attr_pop: group attribution (observed + missing detections) of the B-vs-A margin relative to the population median (what the LLM sees)
  attr_A  : the same attribution relative to the class-A median (a contrastive baseline matched to the intervention)
Stage 'scores' writes per-probe-group scores; stage 'sets' calibrates, for each test fold, a threshold on the other folds' probes
(same classifier type) so that the set {groups with score >= threshold} contains a known cause with probability >= 1-alpha,
and reports coverage and set size on the test fold. Undetected groups never enter a set.
Usage: conformal_cause_sets.py --stage scores --out DIR [--pairs N]; conformal_cause_sets.py --stage sets --out DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))

def pairs():
    out = [(0, "logreg", (ROOT / "logs/current_probes_out.txt").read_text().strip(), (ROOT / "logs/current_models_out.txt").read_text().strip()),
           (0, "mlp", (ROOT / "logs/current_probes_mlp.txt").read_text().strip(), (ROOT / "logs/current_mlp_models_out.txt").read_text().strip())]
    for l in (ROOT / "logs/fold_sets.tsv").read_text().splitlines():
        f, k, e, p, m = l.split("\t"); out.append((int(f), k, p, m))
    return out

def stage_scores(a):
    from ivge.state_farm import load, get_groups
    from ivge.linear import load_model
    from ivge.verify import Verifier
    from ivge.evidence import attribution
    sf = load(); groups, detc = get_groups(sf.names, "v3"); done = 0
    for fold, kind, P, M in pairs():
        f = a.out / f"scores_fold{fold}_{kind}.csv"
        if f.exists(): continue
        if done >= a.pairs: break
        model = load_model(M, fold); tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
        ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=7, detection_cols=detc)
        pr = pd.read_csv(Path(P) / "probes.csv"); X = np.load(Path(P) / "probe_x.npz")["x"]
        cr = pd.read_csv(Path(P) / "cause_recovery_v3groups/cause_recovery.csv"); cr = cr[cr.group != "_summary"].set_index(["probe_id", "group"])
        rows = []
        for _, r in pr[pr.flipped_to_target].iterrows():
            x = X[r.probe_id]; A, B = int(r.source_pred), int(r.new_pred); cause = set(r.known_cause.split(";"))
            ap = attribution(model, x, ver.ref["population"], B, A, groups); aa = attribution(model, x, ver.ref[f"class_{A}"], B, A, groups)
            for g in groups:
                c = cr.loc[(r.probe_id, g)]
                rows.append({"fold": fold, "clf": kind, "probe_id": int(r.probe_id), "driver": r.driver, "edit": r.edit, "group": g, "is_cause": g in cause,
                             "status": c.status, "interv": c.effect if c.status != "undetected" else np.nan,
                             "attr_pop": ap[g]["observed"] + ap[g]["missingness"], "attr_A": aa[g]["observed"] + aa[g]["missingness"],
                             "detected": c.status != "undetected"})
        pd.DataFrame(rows).to_csv(f, index=False); done += 1; print("scored", fold, kind, flush=True)

def stage_sets(a):
    S = pd.concat([pd.read_csv(f) for f in sorted(a.out.glob("scores_fold*_*.csv"))])
    S.to_csv(a.out / "scores_all.csv", index=False); rng = np.random.default_rng(0); res, per = [], []
    for clf, D in S.groupby("clf"):
        for score in ["interv", "attr_pop", "attr_A"]:
            D = D.copy(); D["s"] = D[score].where(D.detected, -np.inf).fillna(-np.inf)
            best = D[D.is_cause].groupby(["fold", "probe_id"]).s.max().rename("cause_score").reset_index()
            for alpha in (0.1, 0.2):
                for k in sorted(D.fold.unique()):
                    cal = best[best.fold != k].cause_score.to_numpy(); n = len(cal)
                    q = np.sort(cal)[max(int(np.floor(alpha * (n + 1))) - 1, 0)]   # lower conformal quantile of cause scores
                    T = D[D.fold == k]; inn = T.s >= q
                    cov = (inn & T.is_cause).groupby(T.probe_id).any().rename("covered")
                    size = inn.groupby(T.probe_id).sum().rename("size")
                    drv = T.groupby("probe_id").driver.first()
                    per.append(pd.concat([cov, size, drv], axis=1).reset_index().assign(clf=clf, score=score, alpha=alpha, fold=k, threshold=q))
    Pp = pd.concat(per); Pp.to_csv(a.out / "per_probe_sets.csv", index=False)
    def cboot(df, col, n=2000):
        g = df.groupby("driver")[col].agg(["sum", "count"]); s = g["sum"].to_numpy(float); c = g["count"].to_numpy(float); k = len(g)
        idx = rng.integers(0, k, (n, k)); est = s[idx].sum(1) / c[idx].sum(1); lo, hi = np.percentile(est, [2.5, 97.5]); return f"{df[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    for (clf, score, alpha), g in Pp.groupby(["clf", "score", "alpha"]):
        g = g.assign(covered=g.covered.astype(float), size=g["size"].astype(float), is_empty=(g["size"] == 0).astype(float), single=(g["size"] == 1).astype(float))
        res.append({"classifier": clf, "score": score, "target_coverage": 1 - alpha, "probes": len(g), "coverage": cboot(g, "covered"),
                    "mean_set_size": cboot(g, "size"), "singleton_sets": f"{g.single.mean():.3f}", "empty_sets": f"{g.is_empty.mean():.3f}",
                    "coverage_by_fold": " ".join(f"{v:.2f}" for v in g.groupby("fold").covered.mean())})
    R = pd.DataFrame(res); R.to_csv(a.out / "summary.csv", index=False); pd.set_option("display.width", 250); print(R.to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["scores", "sets"], required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=99); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    stage_scores(a) if a.stage == "scores" else stage_sets(a)
