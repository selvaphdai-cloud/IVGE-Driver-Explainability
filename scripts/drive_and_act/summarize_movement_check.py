#!/usr/bin/env python3
"""Summarise a dna_movement_check run: coverage, verdicts of the movement checks, numbers not in the evidence, and the cross-tab of
the movement check against the model check (intervention). Pooled over splits 0-2, both classifiers, real chunks and probes.
CIs: bootstrap over test participants (2,000 resamples). Usage: summarize_movement_check.py RUN_DIR"""
import argparse, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("run_dir", type=Path); D = ap.parse_args().run_dir
    ts = f"_{datetime.now():%Y%m%d_%H%M%S}" if (D / "summary.csv").exists() else ""; S = pd.read_csv(D / "statements.csv"); C = pd.read_csv(D / "claims.csv"); rng = np.random.default_rng(0)
    def cb(g, col):
        g = g[g[col].notna()]
        if len(g) == 0: return ""
        t = g.groupby("participant")[col].agg(["sum", "count"]); s = t["sum"].to_numpy(float); n = t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (2000, k)); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f}) n={len(g)}"
    J = S[S.verdict.isin(["supported", "borderline", "contradicted"])].copy()
    for v in ("supported", "borderline", "contradicted"): J[v] = (J.verdict == v).astype(float)
    C["has_B"] = (C.B_n > 0).astype(float); C["has_A"] = (C.A_n > 0).astype(float)
    C["B_status"] = np.where(C.B_n == 0, None, np.where(C.B_contradicted > 0, "contradicted", np.where(C.B_supported == C.B_n, "supported", "borderline")))
    C["B_any_contra"] = np.where(C.B_n > 0, (C.B_contradicted > 0).astype(float), np.nan)
    C["A_any_contra"] = np.where(C.A_n > 0, (C.A_contradicted > 0).astype(float), np.nan)
    C["num_bad"] = np.where(C.C_numbers > 0, (C.C_numbers_not_in_evidence > 0).astype(float), np.nan)
    C["model_contra"] = np.where(C.model_kind == "support", C.model_tier.eq("contradicted").astype(float), np.nan)
    C["model_not_supported"] = np.where(C.model_kind == "support", C.model_tier.isin(["contradicted", "negligible"]).astype(float), np.nan)
    rows = []
    for t, c in C.groupby("tag"):
        j = J[J.tag == t]; jb = j[j.check == "B_text"]; ja = j[j.check == "A_cited"]
        rows.append({"tag": t, "claims": len(c), "claims_with_movement_statement": cb(c, "has_B"), "B_statements_judged": len(jb),
                     "B_statement_supported": cb(jb, "supported"), "B_statement_contradicted": cb(jb, "contradicted"),
                     "B_claims_with_a_contradicted_statement": cb(c, "B_any_contra"), "claims_citing_measurement": cb(c, "has_A"),
                     "A_measurement_nearer_claimed_class": cb(ja, "supported"), "A_measurement_nearer_other_class": cb(ja, "contradicted"),
                     "claims_with_number_not_in_evidence": cb(c, "num_bad"), "model_contradicted (all support claims)": cb(c, "model_contra")})
    R = pd.DataFrame(rows); R.to_csv(D / f"summary{ts}.csv", index=False)
    X = []
    for t, c in C[C.model_kind == "support"].groupby("tag"):
        for st in ("supported", "borderline", "contradicted"):
            g = c[c.B_status == st]
            X.append({"tag": t, "movement_statements": st, "claims": len(g), "model_contradicted": cb(g, "model_contra"), "model_contradicted_or_negligible": cb(g, "model_not_supported")})
        for st, g in (("cited measurement nearer claimed class (all)", c[(c.A_n > 0) & (c.A_contradicted == 0) & (c.A_supported == c.A_n)]), ("cited measurement nearer other class (any)", c[c.A_contradicted > 0])):
            X.append({"tag": t, "movement_statements": st, "claims": len(g), "model_contradicted": cb(g, "model_contra"), "model_contradicted_or_negligible": cb(g, "model_not_supported")})
    X = pd.DataFrame(X); X.to_csv(D / f"crosstab_movement_vs_model{ts}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40); print(R.T.to_string()); print(X.to_string())

if __name__ == "__main__":
    main()
