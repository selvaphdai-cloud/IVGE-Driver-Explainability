#!/usr/bin/env python3
"""Drive&Act cause recovery and conformal cause sets on flipped probes (prediction moved from A to target B).
Scores per probe for the 4 groups and the 12 group@window cells: intervention (cells moved to the class-A typical pose; drop in
the B-vs-A margin), contrastive attribution (Shapley values relative to the class-A median) and population-reference attribution.
Conformal thresholds are calibrated on validation-participant probes of the same split and classifier, and evaluated on
test-participant probes. Stage 'scores' (resumable, one probe folder per call) then stage 'sets'.
Usage: dna_cause_sets.py --stage scores|sets --out DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.evidence import attribution
from ivge.linear import PortableLogReg, PortableMLP

def margin(model, X, a, b):
    l = model.logits(X); return l[:, a] - l[:, b]

def stage_scores(a):
    d = dna.load(); whole, part = dna.groups(d.fidx); y = d.meta.y.to_numpy(); M = ROOT / (ROOT / "logs/current_dna_models.txt").read_text().strip()
    for P in (ROOT / "logs/current_dna_probes.txt").read_text().split():
        P = ROOT / P; s, kind = P.name.split("_split")[1].split("_"); s = int(s); f = a.out / f"scores_split{s}_{kind}.csv"
        if f.exists(): continue
        model = (PortableLogReg if kind == "logreg" else PortableMLP).load(M / f"{kind}_split{s}.npz")
        tr = np.flatnonzero(d.meta[f"split{s}"] == "train"); pop, refs = dna.class_refs(d.x[tr], y[tr])
        pr = pd.read_csv(P / "probes.csv"); X = np.load(P / "probe_x.npz")["x"]; rows = []
        for _, r in pr[pr.flipped_to_target].iterrows():
            x = X[r.probe_id]; A, B = int(r.source_pred), int(r.new_pred)
            at_A = attribution(model, x, refs[A], B, A, part); at_P = attribution(model, x, pop, B, A, part)
            cells = list(part) + list(whole); batch = np.repeat(x[None], 1 + len(cells), 0)
            for c_i, c in enumerate(cells):
                cols = (part.get(c) if c in part else whole[c]); det = cols[np.isfinite(x[cols])]; batch[1 + c_i, det] = refs[A][det]
            m = margin(model, batch, B, A); eff = m[0] - m[1:]
            for c_i, c in enumerate(cells):
                if c in part: aA = at_A[c]["observed"] + at_A[c]["missingness"]; aP = at_P[c]["observed"] + at_P[c]["missingness"]
                else: aA = sum(at_A[f"{c}@{w}"]["observed"] + at_A[f"{c}@{w}"]["missingness"] for w in dna.WINDOWS); aP = sum(at_P[f"{c}@{w}"]["observed"] + at_P[f"{c}@{w}"]["missingness"] for w in dna.WINDOWS)
                cols = (part.get(c) if c in part else whole[c])
                rows.append({"split": s, "clf": kind, "probe_id": int(r.probe_id), "part": r.part, "participant": int(r.participant), "edit_group": r.edit_group,
                             "edit_window": r.edit_window, "cell": c, "level": "window" if "@" in c else "group", "group": c.split("@")[0],
                             "is_cause": (c == r.edit_group) if "@" not in c else (r.edit_window != "whole" and c == f"{r.edit_group}@{r.edit_window}"),
                             "detected": bool(np.isfinite(x[cols]).mean() >= 0.5), "interv": eff[c_i], "attr_A": aA, "attr_pop": aP})
        pd.DataFrame(rows).to_csv(f, index=False); print("scored", P.name, len(rows), flush=True); break

def stage_sets(a):
    S = pd.concat([pd.read_csv(f) for f in sorted(a.out.glob("scores_split*_*.csv"))], ignore_index=True); S.to_csv(a.out / "scores_all.csv", index=False)
    rng = np.random.default_rng(0); res, top = [], []
    def cboot(g, col, n=2000):
        t = g.groupby("participant")[col].agg(["sum", "count"]); s_ = t["sum"].to_numpy(float); c_ = t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (n, k)); e = s_[idx].sum(1) / c_[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    for level, sel in [("group", S.level == "group"), ("window", (S.level == "window") & (S.edit_window != "whole"))]:
        D = S[sel].copy()
        for score in ["interv", "attr_A", "attr_pop"]:
            D["s"] = D[score].where(D.detected, -np.inf).fillna(-np.inf)
            T = D[D.part == "test"]; t1 = T.loc[T.groupby(["split", "clf", "probe_id"]).s.idxmax()]
            for clf, g in t1.groupby("clf"):
                g = g.assign(hit=g.is_cause.astype(float)); top.append({"level": level, "classifier": clf, "score": score, "test_probes": len(g), "top1_is_cause": cboot(g, "hit")})
            for alpha in (0.1, 0.2):
                per = []
                for (s, clf), G in D.groupby(["split", "clf"]):
                    cal = G[(G.part == "val") & G.is_cause].groupby("probe_id").s.max().to_numpy(); n = len(cal)
                    q = np.sort(cal)[max(int(np.floor(alpha * (n + 1))) - 1, 0)]
                    T = G[G.part == "test"]; inn = T.s >= q
                    cov = (inn & T.is_cause).groupby(T.probe_id).any(); size = inn.groupby(T.probe_id).sum(); prt = T.groupby("probe_id").participant.first()
                    per.append(pd.DataFrame({"covered": cov.astype(float), "size": size.astype(float), "participant": prt}).assign(clf=clf, split=s))
                Pp = pd.concat(per)
                for clf, g in Pp.groupby("clf"):
                    res.append({"level": level, "classifier": clf, "score": score, "target_coverage": 1 - alpha, "test_probes": len(g), "coverage": cboot(g, "covered"),
                                "mean_set_size": f"{g['size'].mean():.2f}", "of_cells": 4 if level == "group" else 12})
    R = pd.DataFrame(res); Tt = pd.DataFrame(top); R.to_csv(a.out / "conformal_summary.csv", index=False); Tt.to_csv(a.out / "top1_summary.csv", index=False)
    pd.set_option("display.width", 220); print(Tt.to_string(index=False)); print(R.to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["scores", "sets"], required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); stage_scores(a) if a.stage == "scores" else stage_sets(a)
