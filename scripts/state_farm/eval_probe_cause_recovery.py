#!/usr/bin/env python3
"""Cause recovery on flipped probes (known cause = edited body part). For each probe that flipped from the
source prediction A to the target B, ask two non-LLM explainers which body part makes the model choose B over A:
(1) exact linear attribution relative to the typical training pose: the top-contributing group;
(2) the verifier's contrastive test: each group is moved to the typical pose of class A (training drivers only)
    and is 'verified' if that lowers the B-vs-A margin beyond the displacement-matched null.
Writes cause_recovery.csv and cause_recovery_summary.json into the probe folder (new subfolder)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, get_groups
from ivge.linear import PortableLogReg, load_model
from ivge.evidence import attribution
from ivge.verify import Verifier

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group-set", choices=["v2", "v3"], default="v3"); ap.add_argument("--probes", type=Path, required=True); ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--tag", default="cause_recovery_v1")
    a = ap.parse_args(); out = a.probes / a.tag; out.mkdir(exist_ok=False)
    sf = load(); groups, detc = get_groups(sf.names, a.group_set); model = load_model(a.models, a.fold)
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != a.fold)
    ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=7, detection_cols=detc)
    pr = pd.read_csv(a.probes / "probes.csv"); X = np.load(a.probes / "probe_x.npz")["x"]
    fl = pr[pr.flipped_to_target]; rows = []
    for _, r in fl.iterrows():
        x = X[r.probe_id]; A, Bc = int(r.source_pred), int(r.new_pred); cause = set(r.known_cause.split(";"))
        att = attribution(model, x, ver.ref["population"], Bc, A, groups)
        tot = {g: att[g]["observed"] + att[g]["missingness"] for g in groups}
        top = max(tot, key=tot.get)
        verified = []
        for g in groups:
            t = ver.test(x, g, Bc, A, reference=f"class_{A}")
            rows_g = {"probe_id": int(r.probe_id), "group": g, "status": t.status, "effect": t.effect, "is_cause": g in cause}
            rows.append(rows_g)
            if t.status == "verified": verified.append(g)
        rows.append({"probe_id": int(r.probe_id), "group": "_summary", "attribution_top_group": top, "attribution_top_is_cause": top in cause,
                     "verified_groups": ";".join(verified), "verifier_found_cause": bool(cause & set(verified)),
                     "verifier_false_causes": len(set(verified) - cause), "edit": r.edit, "n_cause_groups": len(cause)})
    df = pd.DataFrame(rows); df.to_csv(out / "cause_recovery.csv", index=False)
    s = df[df.group == "_summary"]; g = df[df.group != "_summary"]
    chance = float((s.n_cause_groups / len(groups)).mean())
    summ = {"flipped_probes": int(len(s)), "attribution_top_group_is_cause": float(s.attribution_top_is_cause.mean()),
            "verifier_found_cause": float(s.verifier_found_cause.mean()),
            "verifier_false_cause_rate_per_noncause_group": float(((g.status == "verified") & ~g.is_cause.astype(bool)).sum() / max((~g.is_cause.astype(bool)).sum(), 1)),
            "verifier_any_false_cause": float((s.verifier_false_causes > 0).mean()),
            "chance_top_group_is_cause": chance,
            "by_edit": s.groupby("edit")[["attribution_top_is_cause", "verifier_found_cause"]].mean().round(3).to_dict()}
    (out / "summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))

if __name__ == "__main__":
    main()
