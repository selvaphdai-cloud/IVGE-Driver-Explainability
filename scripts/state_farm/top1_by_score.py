#!/usr/bin/env python3
"""Known cause ranked first on State Farm flipped probes (paper Table 11 and Fig. 6c): for each probe, the detected group with the
largest score is compared with the edited part, for three scores: interv (model check against the source class's typical pose),
attr_A (attribution against the same pose) and attr_pop (attribution against the population median). CIs: 2,000 bootstrap
resamples of drivers. Reads scores_all.csv in the folder named by logs/current_conformal.txt and writes top1_by_score.csv there."""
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
    d = pointer("current_conformal"); S = pd.read_csv(d / "scores_all.csv"); rng = np.random.default_rng(0); rows = []
    for clf, D in S.groupby("clf"):
        for score in ("interv", "attr_A", "attr_pop"):
            D = D.copy(); D["s"] = D[score].where(D.detected, -np.inf).fillna(-np.inf)
            top = D.loc[D.groupby(["fold", "probe_id"]).s.idxmax()].assign(hit=lambda t: t.is_cause.astype(float))
            g = top.groupby("driver").hit.agg(["sum", "count"]); s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
            idx = rng.integers(0, len(g), (2000, len(g))); e = s[idx].sum(1) / c[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5])
            rows.append({"classifier": clf, "score": score, "top1_is_cause": f"{top.hit.mean():.3f} ({lo:.3f}-{hi:.3f})"})
    R = pd.DataFrame(rows); f = d / "top1_by_score.csv"; f = f if not f.exists() else d / f"top1_by_score_{datetime.now():%Y%m%d_%H%M%S}.csv"; R.to_csv(f, index=False); print("wrote", f); print(R.to_string(index=False))

if __name__ == "__main__":
    main()
