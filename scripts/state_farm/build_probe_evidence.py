#!/usr/bin/env python3
"""Evidence JSONL for flipped probes, so LLM explanations can be scored against known causes. Edits are re-applied
deterministically and checked against the saved probe features. The known cause is stored under 'probe_truth',
which llm_generate_claims.py never sends to the model."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, get_groups, flatten_features, GROUPS_ALL
from ivge.linear import PortableLogReg, load_model
from ivge.pose_edit import class_targets, move_arm, move_head
from ivge.evidence import predicates, evidence_from_x

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group-set", choices=["v2", "v3"], default="v3"); ap.add_argument("--probes", type=Path, required=True); ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-name", default="probe_evidence.jsonl"); a = ap.parse_args()
    out = a.probes / a.out_name; out.parent.mkdir(parents=True, exist_ok=True); assert not out.exists()
    sf = load(); groups, detc = get_groups(sf.names, a.group_set); model = load_model(a.models, a.fold)
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != a.fold); targets = class_targets(sf.raw["body"], sf.y, tr)
    pdf = predicates(sf.raw["body"], sf.raw["face"]); by_class = pdf.iloc[tr].groupby(sf.y[tr]).median()
    ref = np.nanmedian(sf.x[tr], 0); ref = np.where(np.isfinite(ref), ref, 0.0)
    pr = pd.read_csv(a.probes / "probes.csv"); X = np.load(a.probes / "probe_x.npz")["x"]; fl = pr[pr.flipped_to_target]
    max_diff = 0.0
    with open(out, "w") as f:
        for _, r in fl.iterrows():
            i = int(r.sample_index); b0, f0, h0, q0 = (sf.raw[k][i] for k in ("body", "face", "hands", "quality"))
            if r.edit == "move_head":
                b1, f1, _ = move_head(b0, f0, targets[int(r.target_class)]); h1 = h0
            else:
                b1, h1, _ = move_arm(b0, h0, r.edit.split("_")[1], targets[int(r.target_class)]); f1 = f0
            x, _ = flatten_features(b1[None], f1[None], h1[None], q0[None], normalization="torso", visibility_threshold=0.3, groups=GROUPS_ALL)
            x = x[0].astype(np.float32); d = np.abs(np.nan_to_num(x) - np.nan_to_num(X[int(r.probe_id)])).max(); max_diff = max(max_diff, float(d))
            prow = predicates(b1[None], f1[None]).iloc[0]
            ev = evidence_from_x(x, prow, q0, model, groups, by_class, ref, pdf.iloc[tr], detc)
            ev = {"probe_id": int(r.probe_id), "sample_index": i, "fold": a.fold, **ev,
                  "probe_truth": {"edit": r.edit, "known_cause": r.known_cause.split(";"), "source_pred": int(r.source_pred), "target_class": int(r.target_class)}}
            f.write(json.dumps(ev) + "\n")
    print(json.dumps({"probe_evidence_items": int(len(fl)), "max_abs_diff_vs_saved_probe_features": max_diff}))

if __name__ == "__main__":
    main()
