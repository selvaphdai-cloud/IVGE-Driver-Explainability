#!/usr/bin/env python3
"""Drive&Act evidence for LLM runs, per split and classifier: (a) real chunks of test participants, stratified by class
(the same chunks for both classifiers); (b) flipped probes of test participants, with the known cause stored under
'probe_truth' (never sent to the LLM). Usage: build_dna_evidence.py --split S --kind logreg|mlp --n-real 100 --n-probes 100"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.linear import PortableLogReg, PortableMLP

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", type=int, required=True); ap.add_argument("--kind", required=True)
    ap.add_argument("--n-real", type=int, default=100); ap.add_argument("--n-probes", type=int, default=100); ap.add_argument("--seed", type=int, default=20261203); a = ap.parse_args()
    d = dna.load(); whole, part = dna.groups(d.fidx); y = d.meta.y.to_numpy(); sp = d.meta[f"split{a.split}"].to_numpy()
    M = ROOT / (ROOT / "logs/current_dna_models.txt").read_text().strip()
    model = (PortableLogReg if a.kind == "logreg" else PortableMLP).load(M / f"{a.kind}_split{a.split}.npz")
    tr = np.flatnonzero(sp == "train"); pop, refs = dna.class_refs(d.x[tr], y[tr]); pbc = dna.predicate_medians_by_class(d.x[tr], y[tr], d.fidx)
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_dna_evidence_split{a.split}_{a.kind}"; out.mkdir(parents=True)
    rng = np.random.default_rng(a.seed + a.split)                     # same chunks for both classifiers
    te = np.flatnonzero(sp == "test"); order = rng.permutation(te); per = {}
    real = []
    for i in order:                                                    # round-robin over classes until n_real
        c = y[i]
        if per.get(c, 0) < max(1, a.n_real // len(np.unique(y[te])) + 1): real.append(i); per[c] = per.get(c, 0) + 1
        if len(real) >= a.n_real: break
    with open(out / "evidence.jsonl", "w") as f:
        for i in real:
            ev = dna.evidence(d.x[i], model, d.fidx, d.classes, refs, pbc, part)
            f.write(json.dumps({"sample_index": int(i), "split": a.split, "fold": a.split, "participant": int(d.meta.participant[i]), "true_class": int(y[i]), **ev}) + "\n")
    P = ROOT / [p for p in (ROOT / "logs/current_dna_probes.txt").read_text().split() if p.endswith(f"split{a.split}_{a.kind}")][0]
    pr = pd.read_csv(P / "probes.csv"); X = np.load(P / "probe_x.npz")["x"]
    fl = pr[pr.flipped_to_target & (pr.part == "test")]; fl = fl.iloc[rng.permutation(len(fl))[: a.n_probes]]
    (out / "probes").mkdir()
    with open(out / "probes" / "probe_evidence.jsonl", "w") as f:
        for _, r in fl.iterrows():
            ev = dna.evidence(X[r.probe_id], model, d.fidx, d.classes, refs, pbc, part)
            f.write(json.dumps({"probe_id": int(r.probe_id), "sample_index": int(r.sample_index), "split": a.split, "fold": a.split, "participant": int(r.participant), **ev,
                                "probe_truth": {"edit_group": r.edit_group, "edit_window": r.edit_window, "known_cause": r.known_cause,
                                                "source_pred": int(r.source_pred), "target_class": int(r.target_class)}}) + "\n")
    (out / "meta.json").write_text(json.dumps({"split": a.split, "kind": a.kind, "models": str(M), "probes": str(P), "n_real": len(real), "n_probes": len(fl),
                                               "classes_in_real": int(len(per)), "attribution_reference": "runner_up_class_median"}, indent=2))
    print(out, len(real), len(fl))

if __name__ == "__main__":
    main()
