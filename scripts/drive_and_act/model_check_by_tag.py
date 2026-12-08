#!/usr/bin/env python3
"""Model-check results of support claims per explanation source on Drive&Act (paper Table 14 and Fig. 11a): share of claims whose
direction agrees with the model's evidence, share contradicted by the model check (effect <= -0.2), contradicted or negligible,
and share of claims about one third of the clip. CIs: 2,000 bootstrap resamples of test participants.
Reads claims.csv in the summary folder named by logs/current_dna_llm_summary_d0.txt (summarize_dna_llm.py with the d1, d0 and
template tags) and writes model_check_by_tag.csv there."""
from __future__ import annotations
import argparse
from datetime import datetime
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.paths import pointer

def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # --help only
    d = pointer("current_dna_llm_summary_d0"); C = pd.read_csv(d / "claims.csv"); S = C[C.kind == "support"].copy(); rng = np.random.default_rng(0)
    S["agree"] = (S.narration == "consistent").astype(float); S["contra"] = S.tier.eq("contradicted").astype(float)
    S["cn"] = S.tier.isin(["contradicted", "negligible"]).astype(float)
    def cb(g, col):
        t = g.groupby("participant")[col].agg(["sum", "count"]); s, n = t["sum"].to_numpy(float), t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (2000, k)); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    rows = [{"tag": t, "support_claims": len(g), "direction_agrees_with_model_evidence": cb(g, "agree"), "contradicted_by_intervention": cb(g, "contra"),
             "contradicted_or_negligible": cb(g, "cn"), "claims_about_one_third": f"{(g.window != 'whole_clip').mean():.3f}"} for t, g in S.groupby("tag")]
    R = pd.DataFrame(rows); f = d / "model_check_by_tag.csv"; f = f if not f.exists() else d / f"model_check_by_tag_{datetime.now():%Y%m%d_%H%M%S}.csv"; R.to_csv(f, index=False); print("wrote", f); print(R.to_string(index=False))

if __name__ == "__main__":
    main()
