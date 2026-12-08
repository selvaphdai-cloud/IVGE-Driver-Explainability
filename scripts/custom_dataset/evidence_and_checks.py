#!/usr/bin/env python3
"""What do the State Farm models rely on when they see Custom Collected Dataset frames? For every Custom Collected Dataset driver frame (and, for comparison,
a sample of held-out State Farm test images of the same fold) and every body-part group: the contrastive group Shapley
value against the runner-up class's typical pose (as in the paper's evidence) and the model check of the claim
'this group pushes toward the prediction' (intervention to the runner-up's typical pose, displacement-matched null).
One CSV per (dataset, classifier, fold); resumable. Usage: evidence_and_checks.py --out DIR [--n-sf 300]"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.state_farm import load as load_sf, get_groups
from ivge.linear import load_model
from ivge.verify import Verifier
from ivge.evidence import attribution
from recognition_transfer import MODELS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--n-sf", type=int, default=300)
    ap.add_argument("--max-sets", type=int, default=99); ap.add_argument("--budget-s", type=float, default=150)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    sf = load_sf(); am = amrita.load("harmonised"); groups, detc = get_groups(sf.names, "v3"); assert sf.names == am.names
    done = 0
    for kind, M in MODELS.items():
        for fold in range(5):
            for ds in ("amrita", "state_farm"):
                f = a.out / f"checks_{ds}_{kind}_fold{fold}.csv"
                if f.exists(): continue
                if done >= a.max_sets or time.time() - t0 > a.budget_s: print("stopping; rerun to continue", flush=True); return
                model = load_model(M, fold); tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
                ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=11, detection_cols=detc)
                if ds == "amrita":
                    idx = np.flatnonzero(am.driver); X = am.x; ytrue = am.y; vid = am.video
                else:
                    te = np.flatnonzero(sf.folds.fold.to_numpy() == fold); idx = np.sort(np.random.default_rng(20261206 + fold).choice(te, a.n_sf, replace=False))
                    X = sf.x; ytrue = sf.y; vid = sf.meta.subject_id.to_numpy()
                P = model.proba(X[idx]); rows = []
                for r, i in enumerate(idx):
                    o = np.argsort(-P[r]); yh, y2 = int(o[0]), int(o[1]); ref = f"class_{y2}"
                    att = attribution(model, X[i], ver.ref[ref], yh, y2, groups)
                    for g in groups:
                        t = ver.test(X[i], g, yh, y2, reference=ref, sign=1)
                        rows.append({"dataset": ds, "clf": kind, "fold": fold, "sample_index": int(i), "source": vid[i], "true": int(ytrue[i]), "pred": yh, "runner_up": y2,
                                     "p_pred": float(P[r, yh]), "group": g, "shapley": att[g]["observed"], "missingness": att[g]["missingness"],
                                     "status": t.status, "tier": t.tier, "effect": t.effect})
                pd.DataFrame(rows).to_csv(f, index=False); done += 1; print("wrote", f.name, f"{time.time()-t0:.0f}s", flush=True)
    print("all sets done")

if __name__ == "__main__":
    main()
