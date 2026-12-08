#!/usr/bin/env python3
"""Paired comparison of two State Farm summaries on the same items (paper: evidence v3 vs v4), e.g. qwen3.6 with
prompt v3 (population reference) vs prompt v4 (contrastive evidence). Items are paired by (fold, classifier, set, key); the
difference in the share of flipped probes whose first claim (or any claim) names the edited part gets a 95% CI from 2,000 paired
bootstrap resamples of drivers. Usage: compare_runs.py --a DIR_A --tag-a qwen3.6_latest --b DIR_B --tag-b qwen3.6_latest"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", type=Path, required=True); ap.add_argument("--tag-a", required=True)
    ap.add_argument("--b", type=Path, required=True); ap.add_argument("--tag-b", required=True); x = ap.parse_args()
    k = ["fold", "clf", "kind_set", "key"]; cols = ["unverified_first_claim_is_cause", "unverified_names_cause"]
    def load(d, t):
        I = pd.read_csv(d / "items.csv"); I = I[(I.tag == t) & (I.kind_set == "probes")].copy()
        for c in cols: I[c] = I[c].map(lambda v: 1.0 if v is True or v == "True" or v == 1 else 0.0)
        return I[k + ["driver"] + cols]
    M = load(x.a, x.tag_a).merge(load(x.b, x.tag_b), on=k + ["driver"], suffixes=("_a", "_b")); rng = np.random.default_rng(0)
    for c in cols:
        dif = (M[c + "_b"] - M[c + "_a"]); g = dif.groupby(M.driver).agg(["sum", "count"]); s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
        idx = rng.integers(0, len(g), (2000, len(g))); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5])
        print(f"{c}: {M[c + '_a'].mean():.3f} -> {M[c + '_b'].mean():.3f}; difference {dif.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); {len(M)} probes")

if __name__ == "__main__":
    main()
