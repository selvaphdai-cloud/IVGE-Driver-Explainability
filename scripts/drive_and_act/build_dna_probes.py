#!/usr/bin/env python3
"""Drive&Act probes with known causes. For source chunks of validation and test participants, a real trajectory of one body part
(right arm, left arm or head) is transplanted from a chunk of another class recorded by a training participant, over the whole
clip or one third of it. Arms move relative to the source's own shoulder; the head moves relative to the neck. Features are
updated by the change the edit makes (edited minus original sequence features), so unedited parts keep their original
features exactly. Known cause = the edited group (and window). Writes probes.csv and probe_x.npz.
Usage: build_dna_probes.py --split S --kind logreg|mlp --out DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.linear import PortableLogReg, PortableMLP

ANCHOR = {"right_arm": "rShoulder", "left_arm": "lShoulder", "head": "neck"}
EDITS = [("right_arm", "whole"), ("left_arm", "whole"), ("head", "whole")] + [(g, w) for g in ("right_arm", "left_arm") for w in dna.WINDOWS]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", type=int, required=True); ap.add_argument("--kind", required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--per-class", type=int, default=10); ap.add_argument("--targets", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261203); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    d = dna.load(with_seq=True); J = {j: i for i, j in enumerate(dna.JOINTS)}; y = d.meta.y.to_numpy(); sp = d.meta[f"split{a.split}"].to_numpy()
    M = ROOT / (ROOT / "logs/current_dna_models.txt").read_text().strip()
    model = (PortableLogReg if a.kind == "logreg" else PortableMLP).load(M / f"{a.kind}_split{a.split}.npz")
    rng = np.random.default_rng(a.seed + a.split)
    def complete(i, g):
        idx = [J[j] for j in dna.GROUP_JOINTS[g][:4]] + [J[ANCHOR[g]]]
        return np.isfinite(d.seq[i][:, idx]).all()
    tr = np.flatnonzero(sp == "train"); cnt = pd.Series(y[tr]).value_counts(); targets_ok = cnt[cnt >= 20].index.to_numpy()
    donors = {(g, c): [i for i in tr[y[tr] == c] if complete(i, g)] for g in ANCHOR for c in targets_ok}
    src = []
    for part in ("val", "test"):
        idx = np.flatnonzero(sp == part)
        for c in np.unique(y[idx]):
            pool = idx[y[idx] == c]; src += list(rng.choice(pool, size=min(a.per_class, len(pool)), replace=False))
    p0 = model.proba(d.x[src]).argmax(1); rows, X = [], []
    for s_i, (i, A) in enumerate(zip(src, p0)):
        f0 = dna.features_from_seq(d.seq[i], int(d.meta.n_frames[i]))
        for g, w in EDITS:
            if not complete(i, g): continue
            choices = [c for c in targets_ok if c != A and len(donors[(g, c)])]
            for B in rng.choice(choices, size=min(a.targets, len(choices)), replace=False):
                k = rng.choice(donors[(g, B)]); S = d.seq[i].copy(); D_ = d.seq[k]
                frames = np.arange(30) if w == "whole" else np.array_split(np.arange(30), 3)[dna.WINDOWS.index(w)]
                for j in dna.GROUP_JOINTS[g]:
                    if not np.isfinite(D_[:, J[j]]).all(): continue
                    if g == "head":
                        S[frames, J[j]] = D_[frames, J[j]]
                    else:
                        S[frames, J[j]] = S[frames, J[ANCHOR[g]]] + (D_[frames, J[j]] - D_[frames, J[ANCHOR[g]]])
                xe = d.x[i] + (dna.features_from_seq(S, int(d.meta.n_frames[i])) - f0)
                xe = np.where(np.isnan(d.x[i]) & np.isnan(xe), np.nan, xe)
                rows.append({"probe_id": len(rows), "sample_index": int(i), "part": sp[i], "participant": int(d.meta.participant[i]), "true_class": int(y[i]),
                             "source_pred": int(A), "edit_group": g, "edit_window": w, "target_class": int(B), "donor_index": int(k),
                             "known_cause": g if w == "whole" else f"{g}@{w}"}); X.append(xe.astype(np.float32))
    X = np.stack(X); P = pd.DataFrame(rows); pn = model.proba(X).argmax(1)
    P["new_pred"] = pn; P["flipped_to_target"] = pn == P.target_class; P["prediction_changed"] = pn != P.source_pred
    P.to_csv(a.out / "probes.csv", index=False); np.savez_compressed(a.out / "probe_x.npz", x=X)
    s = {"split": a.split, "kind": a.kind, "sources": len(src), "probes": len(P), "flipped": int(P.flipped_to_target.sum()),
         "flip_rate_by_edit": {f"{g}@{w}": round(float(v), 3) for (g, w), v in P.groupby(["edit_group", "edit_window"]).flipped_to_target.mean().items()},
         "flipped_by_part": P[P.flipped_to_target].part.value_counts().to_dict()}
    (a.out / "summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s))

if __name__ == "__main__":
    main()
