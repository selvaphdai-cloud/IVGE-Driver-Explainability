#!/usr/bin/env python3
"""Driver-disjoint State Farm folds used in the paper. Each of the 26 drivers belongs to exactly one test fold; the driver lists
are in configs/state_farm_fold_drivers.csv (created by the KG-NAR benchmark with StratifiedGroupKFold(5, shuffle=True,
random_state=20261101), scikit-learn 1.9.1). Assigning folds from these lists gives the paper's folds with any scikit-learn
version; --regenerate re-runs StratifiedGroupKFold instead (the result can differ between scikit-learn versions).
Writes fold_assignments.csv (and fold_subjects.csv) at the path set in configs/paths.json.
Usage: make_folds.py [--features DIR] [--regenerate] [--seed 20261101]"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.paths import PATHS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", type=Path, default=None); ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--seed", type=int, default=20261101); a = ap.parse_args()
    feats = a.features or PATHS.state_farm_features
    m = pd.read_csv(feats / "metadata.csv", dtype=str, keep_default_na=False); m["sample_index"] = m.sample_index.astype(int)
    groups = m.subject_id.to_numpy(); assign = m[["sample_index", "sample_id", "subject_id", "class_label"]].copy(); assign["fold"] = -1
    if a.regenerate:
        from sklearn.model_selection import StratifiedGroupKFold
        y = m.class_label.str.extract(r"c(\d+)", expand=False).astype(int).to_numpy()
        for fold, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=a.seed).split(np.zeros(len(y)), y, groups)):
            assign.loc[te, "fold"] = fold
    else:
        fd = pd.read_csv(ROOT / "configs" / "state_farm_fold_drivers.csv")
        of = {d: int(r.fold) for r in fd.itertuples() for d in r.test_subjects.split(";")}
        missing = sorted(set(groups) - set(of)); assert not missing, f"drivers without a fold: {missing}"
        assign["fold"] = [of[g] for g in groups]
    rows = []
    for fold in range(5):
        te = assign.fold.to_numpy() == fold; ts, vs = set(groups[~te]), set(groups[te]); assert ts.isdisjoint(vs)
        rows.append({"fold": fold, "seed": a.seed, "train_subjects": ";".join(sorted(ts)), "test_subjects": ";".join(sorted(vs)), "train_count": int((~te).sum()), "test_count": int(te.sum())})
    out = PATHS.state_farm_folds if a.features is None else feats / "fold_assignments.csv"
    out.parent.mkdir(parents=True, exist_ok=True); assign.to_csv(out, index=False); pd.DataFrame(rows).to_csv(out.parent / "fold_subjects.csv", index=False)
    print(out, assign.fold.value_counts().sort_index().to_dict())

if __name__ == "__main__":
    main()
