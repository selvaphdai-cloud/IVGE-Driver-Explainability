#!/usr/bin/env python3
"""Build evidence JSONL for held-out images of one fold (stratified sample by true class).
Usage: build_evidence.py --fold 0 --per-class 50 --out results/<dir>"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, get_groups
from ivge.linear import PortableLogReg, load_model
from ivge.evidence import predicates, build_evidence

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group-set", choices=["v2", "v3"], default="v3"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--models", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    sf = load(); groups, detc = get_groups(sf.names, a.group_set); model = load_model(a.models, a.fold)
    fold = sf.folds.fold.to_numpy(); tr = np.flatnonzero(fold != a.fold); te = np.flatnonzero(fold == a.fold)
    pdf = predicates(sf.raw["body"], sf.raw["face"]); pdf.to_csv(a.out / "predicates_all_images.csv", index_label="sample_index")
    by_class = pdf.iloc[tr].groupby(sf.y[tr]).median()
    ref = np.nanmedian(sf.x[tr], 0); ref = np.where(np.isfinite(ref), ref, 0.0)
    rng = np.random.default_rng(a.seed); sel = []
    for c in range(10):
        pool = te[sf.y[te] == c]; sel += list(rng.choice(pool, size=min(a.per_class, len(pool)), replace=False))
    sel = np.sort(np.array(sel)); max_err = 0.0
    with open(a.out / "evidence.jsonl", "w") as f:
        for i in sel:
            ev = build_evidence(int(i), a.fold, sf, model, groups, pdf, by_class, ref, pdf.iloc[tr], sf.raw["quality"][i], detc)
            lp = model.logits(sf.x[i][None])[0] - model.logits(ref[None])[0]
            max_err = max(max_err, abs(ev["_attribution_check"] - (lp[ev["prediction"]["class_id"]] - lp[ev["runner_up"]["class_id"]])))
            f.write(json.dumps(ev) + "\n")
    meta = {"fold": a.fold, "n_images": int(len(sel)), "per_class": a.per_class, "drivers": sorted(set(sf.meta.subject_id[sel])),
            "attribution_decomposition_max_abs_error": float(max_err), "group_set": a.group_set, "models": str(a.models), "groups": {g: len(c) for g, c in groups.items()}}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2)); print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
