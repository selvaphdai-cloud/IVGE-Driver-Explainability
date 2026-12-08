#!/usr/bin/env python3
"""Evidence v4 (contrastive): the same items as an existing v3 evidence file, but group contributions are computed relative to
the typical pose (training-driver median) of the RUNNER-UP class instead of the population median. Prediction, runner-up and
predicates are copied from v3 (they do not depend on the reference). Only items already explained by --only-keys-from are kept,
so v3 and v4 LLM runs cover the same items. Output: <v3 dir>/../evidence_v4/<same file name>, never overwritten.
Usage: build_evidence_v4.py --evidence V3.jsonl --models M [--probes P] --only-keys-from L.jsonl"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, get_groups
from ivge.linear import load_model
from ivge.verify import Verifier
from ivge.evidence import attribution

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", type=Path, required=True); ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--probes", type=Path); ap.add_argument("--only-keys-from", type=Path, required=True); a = ap.parse_args()
    v3 = [json.loads(l) for l in a.evidence.read_text().splitlines() if l.strip()]
    keys = {json.loads(l)["key"] for l in a.only_keys_from.read_text().splitlines() if l.strip()}
    key = lambda ev: str(ev.get("probe_id", ev["sample_index"]))
    v3 = [ev for ev in v3 if key(ev) in keys]; assert len(v3) == len(keys), (len(v3), len(keys))
    fold = v3[0]["fold"]; out = a.evidence.parent.parent / "evidence_v4" / a.evidence.name
    if a.evidence.parent.name != "evidence_v3": out = a.evidence.parent / "evidence_v4" / a.evidence.name
    out.parent.mkdir(parents=True, exist_ok=True); assert not out.exists(), out
    sf = load(); groups, detc = get_groups(sf.names, "v3"); model = load_model(a.models, fold)
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
    ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=11, detection_cols=detc)  # same references as the verifier
    X = np.load(a.probes / "probe_x.npz")["x"] if a.probes else None
    with open(out, "w") as f:
        for ev in v3:
            x = X[ev["probe_id"]] if "probe_id" in ev else sf.x[ev["sample_index"]]
            yh, y2 = ev["prediction"]["class_id"], ev["runner_up"]["class_id"]
            p = model.proba(x[None])[0]; assert int(np.argmax(p)) == yh
            att = attribution(model, x, ver.ref[f"class_{y2}"], yh, y2, groups)
            new = dict(ev); new["groups"] = [dict(g, contribution_to_prediction_vs_runner_up=round(att[g["group"]]["observed"], 3),
                                                   contribution_from_missing_detections=round(att[g["group"]]["missingness"], 3)) for g in ev["groups"]]
            new["attribution_reference"] = "runner_up_class_median"; new["_attribution_check"] = att["_check_total"]
            f.write(json.dumps(new) + "\n")
    print(out, len(v3))

if __name__ == "__main__":
    main()
