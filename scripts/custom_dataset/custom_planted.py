#!/usr/bin/env python3
"""Planted reliance on Custom Collected Dataset frames. The stage-2 planted models (fold-0 training drivers; every feature outside one body-part
group row-permuted, so the model can only use that group) are applied unchanged to the Custom Collected Dataset driver frames. For each
frame, the claim 'group G supports the prediction over the runner-up' is tested for every group: with the effect-only rule
(effect >= 0.2, as in KG-NAR masking) and with the displacement-matched null (verifier, seed 1, population reference, as in
stage 2). Summaries follow the paper's masking ablation: per planted model, the share of accepted claims about other groups
(false acceptance) and about the planted group (true acceptance), undetected claims excluded; then mean and max over models."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.state_farm import load as load_sf, get_groups
from ivge.linear import PortableLogReg, PortableMLP
from ivge.verify import Verifier, asdict

PLANTED = {"logreg": pointer("current_planted_logreg_v3"), "mlp": pointer("current_planted_mlp")}  # State Farm planted-reliance models

def summarize(df):
    x = df[df.status != "undetected"].copy(); x["false"] = x.group != x.planted; out = {}
    for rule, acc in (("effect_only", x.effect >= 0.2), ("matched_null", x.status.eq("verified"))):
        x["acc"] = acc; f = x[x["false"]].groupby("planted").acc.mean(); t = x[~x["false"]].groupby("planted").acc.mean()
        out[rule] = {"false_acceptance_mean": round(float(f.mean()), 4), "false_acceptance_max": round(float(f.max()), 4), "true_acceptance_mean": round(float(t.mean()), 4)}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--budget-s", type=float, default=150)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    sf = load_sf(); am = amrita.load("harmonised"); groups, detc = get_groups(sf.names, "v3")
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != 0); idx = np.flatnonzero(am.driver)
    for kind, P in PLANTED.items():
        for gp in groups:
            f = a.out / f"claims_{kind}_planted_{gp}.csv"
            if f.exists(): continue
            if time.time() - t0 > a.budget_s: print("stopping; rerun", flush=True); return
            model = (PortableLogReg if kind == "logreg" else PortableMLP).load(P / f"planted_{gp}.npz")
            ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=1, detection_cols=detc)
            p = model.proba(am.x[idx]); o = np.argsort(-p, 1); rows = []
            for r, i in enumerate(idx):
                for g in groups:
                    t = ver.test(am.x[i], g, int(o[r, 0]), int(o[r, 1]))
                    rows.append({"clf": kind, "planted": gp, "sample_index": int(i), **asdict(t)})
            pd.DataFrame(rows).to_csv(f, index=False); print("done", kind, gp, f"{time.time()-t0:.0f}s", flush=True)
    res = {}
    for kind in PLANTED:
        df = pd.concat([pd.read_csv(a.out / f"claims_{kind}_planted_{g}.csv") for g in groups]); res[f"amrita_planted_{kind}"] = summarize(df)
    (a.out / "summary.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
