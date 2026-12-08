#!/usr/bin/env python3
"""Masking ablation (paper Table 10 and Fig. 6a,b): accepting a claim on its masking effect alone (effect >= 0.2, the KG-NAR
explanation-cited masking rule) versus with the displacement-matched null (State Farm planted-reliance models) or the conformal
threshold (Drive&Act probes of test participants).
State Farm: per planted model, the share of accepted claims about other groups (false acceptance) and about the planted group
(true acceptance), undetected claims excluded; mean and maximum over the eight planted models.
Drive&Act: group-level model-check scores of flipped test probes; effect-only accepts every detected group with effect >= 0.2;
the 90% conformal rule uses the threshold calibrated on validation-participant probes of the same split and classifier.
Inputs: logs/current_planted_logreg_v3.txt, logs/current_planted_mlp.txt (eval folders eval_logreg_v3, eval_mlp_v3) and
logs/current_dna_cause_sets.txt. Writes results/<ts>_masking_ablation/summary.json and logs/current_masking_ablation.txt."""
from __future__ import annotations
import argparse
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.paths import pointer

def planted(df):
    x = df[df.status != "undetected"].copy(); x["false"] = x.group != x.planted; out = {}
    for rule, acc in (("effect_only", x.effect >= 0.2), ("matched_null", x.status.eq("verified"))):
        x["acc"] = acc; f = x[x["false"]].groupby("planted").acc.mean(); t = x[~x["false"]].groupby("planted").acc.mean()
        out[rule] = {"false_acceptance_mean": round(float(f.mean()), 4), "false_acceptance_max": round(float(f.max()), 4), "true_acceptance_mean": round(float(t.mean()), 4)}
    return out

def dna_probes(G):
    G = G.copy(); G["s"] = G.interv.where(G.detected, -np.inf).fillna(-np.inf); res = {}
    for clf, D in G.groupby("clf"):
        T = D[D.part == "test"]; key = ["split", "probe_id"]; idx = T.groupby(key).size().index
        acc = T[T.detected & (T.interv >= 0.2)]
        n = acc.groupby(key).size().reindex(idx, fill_value=0); hit = acc[acc.is_cause].groupby(key).size().reindex(idx, fill_value=0) > 0
        r = {"effect_only": {"groups_accepted_per_probe": round(float(n.mean()), 2), "precision": round(float(acc.is_cause.mean()), 3), "probes_with_cause_accepted": round(float(hit.mean()), 3)}}
        sizes, cov, num, den = [], [], 0, 0
        for _, Ds in D.groupby("split"):
            cal = np.sort(Ds[(Ds.part == "val") & Ds.is_cause].groupby("probe_id").s.max().to_numpy()); q = cal[max(int(np.floor(0.1 * (len(cal) + 1))) - 1, 0)]
            Ts = Ds[Ds.part == "test"]; inn = Ts.s >= q
            sizes += list(inn.groupby(Ts.probe_id).sum()); cov += list((inn & Ts.is_cause).groupby(Ts.probe_id).any()); num += int((inn & Ts.is_cause).sum()); den += int(inn.sum())
        r["conformal90"] = {"groups_accepted_per_probe": round(float(np.mean(sizes)), 2), "precision": round(num / den, 3), "probes_with_cause_accepted": round(float(np.mean(cov)), 3)}
        res[f"drive_and_act_probes_{clf}"] = r
    return res

def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # --help only
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_masking_ablation"; out.mkdir(parents=True)
    summ = {}
    for kind, ptr, tag in (("logreg", "current_planted_logreg_v3", "eval_logreg_v3"), ("mlp", "current_planted_mlp", "eval_mlp_v3")):
        summ[f"state_farm_planted_{kind}"] = planted(pd.read_csv(pointer(ptr) / tag / "planted_claims.csv"))
    S = pd.read_csv(pointer("current_dna_cause_sets") / "scores_all.csv"); summ.update(dna_probes(S[S.level == "group"]))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    (out / "README.md").write_text("Masking ablation; see scripts/analysis/masking_ablation.py.\n")
    (ROOT / "logs" / "current_masking_ablation.txt").write_text(str(out.relative_to(ROOT))); print(json.dumps(summ, indent=2))

if __name__ == "__main__":
    main()
