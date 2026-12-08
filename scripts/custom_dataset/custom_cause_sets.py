#!/usr/bin/env python3
"""Known-cause recovery and conformal coverage on the Custom Collected Dataset probes.
Cause ranked first: share of flipped probes whose top detected group under each score is an edited part.
Conformal sets (score = model-check effect, as in the paper): {detected groups with effect >= threshold}.
  state_farm_threshold : the threshold calibrated on State Farm probes of held-out drivers for that fold
                         (per_probe_sets.csv in the folder named by logs/current_conformal.txt), applied unchanged.
  amrita_recalibrated  : leave-one-recording-out: threshold from the custom-dataset probes of the other videos (all folds, same classifier).
CIs: 2,000 bootstrap resamples of Custom Collected Dataset source frames (probes from one frame stay together); frames come from one driver,
so these intervals ignore between-driver variation. Usage: custom_cause_sets.py --probes DIR --out DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
SFC = pointer("current_conformal")  # State Farm conformal thresholds

def boot(df, col, unit="sample_index", n=2000, seed=0):
    g = df.groupby(unit)[col].agg(["sum", "count"]); s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g))); est = s[idx].sum(1) / c[idx].sum(1)
    return float(df[col].mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probes", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    S = pd.concat([pd.read_csv(f) for f in sorted(a.probes.glob("*/scores.csv"))]); S.to_csv(a.out / "scores_all.csv", index=False)
    res = []
    # cause ranked first
    for clf, D in S.groupby("clf"):
        for score in ("interv", "attr_A", "attr_pop"):
            d = D.copy(); d["s"] = d[score].where(d.detected, -np.inf).fillna(-np.inf)
            top = d.loc[d.groupby(["fold", "probe_id"]).s.idxmax()] if False else d.sort_values("s", ascending=False).groupby(["fold", "probe_id"]).head(1)
            top = top.assign(hit=top.is_cause.astype(float)); m, lo, hi = boot(top, "hit")
            res.append({"analysis": "cause_ranked_first", "clf": clf, "score": score, "probes": len(top), "value": m, "lo": lo, "hi": hi})
    # conformal sets
    sfp = pd.read_csv(SFC / "per_probe_sets.csv"); thr = sfp[sfp.score == "interv"].groupby(["clf", "alpha", "fold"]).threshold.first()
    sf_cov = sfp[sfp.score == "interv"].groupby(["clf", "alpha"]).agg(coverage=("covered", "mean"), size=("size", "mean")).reset_index()
    per = []
    for clf, D in S.groupby("clf"):
        D = D.copy(); D["s"] = D.interv.where(D.detected, -np.inf).fillna(-np.inf)
        best = D[D.is_cause].groupby(["fold", "probe_id"]).agg(cause_score=("s", "max"), video=("video", "first")).reset_index()
        for alpha in (0.1, 0.2):
            for fold in range(5):  # State Farm thresholds
                q = thr.loc[(clf, alpha, fold)]; T = D[D.fold == fold]; inn = T.s >= q
                cov = (inn & T.is_cause).groupby(T.probe_id).any(); size = inn.groupby(T.probe_id).sum(); src = T.groupby("probe_id").sample_index.first()
                per.append(pd.DataFrame({"covered": cov, "size": size, "sample_index": src}).reset_index().assign(clf=clf, alpha=alpha, fold=fold, method="state_farm_threshold", threshold=q))
            for v in sorted(D.video.unique()):  # leave-one-video-out recalibration
                cal = best[best.video != v].cause_score.to_numpy(); n = len(cal)
                q = np.sort(cal)[max(int(np.floor(alpha * (n + 1))) - 1, 0)]
                T = D[D.video == v]; inn = T.s >= q; key = [T.fold, T.probe_id]
                cov = (inn & T.is_cause).groupby(key).any(); size = inn.groupby(key).sum(); src = T.groupby(key).sample_index.first()
                per.append(pd.DataFrame({"covered": cov, "size": size, "sample_index": src}).reset_index().assign(clf=clf, alpha=alpha, method="amrita_recalibrated", held_out_video=v, threshold=q))
    P = pd.concat(per); P["covered"] = P.covered.astype(float); P["size"] = P["size"].astype(float); P.to_csv(a.out / "per_probe_sets.csv", index=False)
    for (clf, alpha, method), g in P.groupby(["clf", "alpha", "method"]):
        m, lo, hi = boot(g, "covered"); sm, slo, shi = boot(g, "size")
        res.append({"analysis": f"conformal_{method}", "clf": clf, "score": "interv", "target": 1 - alpha, "probes": len(g), "value": m, "lo": lo, "hi": hi,
                    "mean_set_size": sm, "size_lo": slo, "size_hi": shi, "thresholds": " ".join(f"{t:.2f}" for t in g.groupby(["fold" if method.startswith("state") else "held_out_video"]).threshold.first())})
    for _, r in sf_cov.iterrows():
        res.append({"analysis": "conformal_state_farm_reference", "clf": r.clf, "score": "interv", "target": 1 - r.alpha, "value": r.coverage, "mean_set_size": r["size"]})
    R = pd.DataFrame(res); R.to_csv(a.out / "summary.csv", index=False); pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
    fl = {f.parent.name: json.loads(f.read_text()) for f in sorted(a.probes.glob("*/summary.json"))}
    (a.out / "probe_counts.json").write_text(json.dumps(fl, indent=2))
    print({k: (v["flipped"], v["probes"]) for k, v in fl.items()}, "total flipped", sum(v["flipped"] for v in fl.values()))
    print(S.groupby(["clf", "edit"]).probe_id.nunique() if False else S.drop_duplicates(["clf", "fold", "probe_id"]).groupby(["clf", "edit"]).size())

if __name__ == "__main__":
    main()
