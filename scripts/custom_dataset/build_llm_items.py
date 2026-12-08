#!/usr/bin/env python3
"""Evidence for LLM explanations of Custom Collected Dataset items, in the stage-2 format (contrastive evidence v4: group contributions against
the runner-up class's typical pose; predicates with State Farm training percentiles and class-typical values). Per
(classifier, fold): --n-real Custom Collected Dataset driver frames (spread over true classes) and --n-probe flipped probes (spread over edits).
sample_index is None (stage-2 scripts read it as a fallback key). Real frames and probes share one feature array (items/<set>/probe_x.npz); every item has a probe_id into it, so
stage-2 verify_llm_claims.py runs unchanged with --probes items/<set>. Known causes are stored under probe_truth, which the
LLM never sees. Also writes the KG-NAR template claims for every set."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from ivge.state_farm import load as load_sf, get_groups
from ivge.linear import load_model
from ivge.verify import Verifier
from ivge.evidence import predicates, evidence_from_x
from recognition_transfer import MODELS
sys.path.insert(0, str(ROOT / "scripts" / "llm"))
from template_claims import claims_for

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probes", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-real", type=int, default=12); ap.add_argument("--n-probe", type=int, default=12); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    sf = load_sf(); am = amrita.load("harmonised"); groups, detc = get_groups(sf.names, "v3")
    pdf_sf = predicates(sf.raw["body"], sf.raw["face"]); pdf_am = predicates(am.raw["body"], am.raw["face"])
    for kind, M in MODELS.items():
        for fold in range(5):
            name = f"{kind}_fold{fold}"; d = a.out / name; d.mkdir(); rng = np.random.default_rng(20261206 + 100 * (kind == "mlp") + fold)
            model = load_model(M, fold); tr = np.flatnonzero(sf.folds.fold.to_numpy() != fold)
            ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=11, detection_cols=detc)
            by_class = pdf_sf.iloc[tr].groupby(sf.y[tr]).median()
            # real frames: cycle through the true classes, one random unused frame each, until n_real
            pools = {c: list(rng.permutation(np.flatnonzero((am.y == c) & am.driver))) for c in sorted(set(am.y))}; real = []
            while len(real) < a.n_real:
                for c in rng.permutation(sorted(pools)):
                    if pools[c] and len(real) < a.n_real: real.append(int(pools[c].pop()))
            P = pd.read_csv(a.probes / name / "probes.csv"); PX = np.load(a.probes / name / "probe_x.npz")["x"]; fl = P[P.flipped_to_target]
            per_edit = {e: list(rng.permutation(g.probe_id.to_numpy())) for e, g in fl.groupby("edit")}; pro = []
            while len(pro) < a.n_probe:
                for e in sorted(per_edit):
                    if per_edit[e] and len(pro) < a.n_probe: pro.append(int(per_edit[e].pop()))
            X = np.concatenate([am.x[real], PX[pro]]).astype(np.float32); np.savez_compressed(d / "probe_x.npz", x=X)
            items = []
            for row, i in enumerate(real):
                x = X[row]; p = model.proba(x[None])[0]; y2 = int(np.argsort(-p)[1])
                ev = evidence_from_x(x, pdf_am.loc[i], am.raw["quality"][i], model, groups, by_class, ver.ref[f"class_{y2}"], pdf_sf.iloc[tr], detc)
                assert ev["runner_up"]["class_id"] == y2
                items.append({"probe_id": row, "sample_index": None, "amrita_index": i, "image": am.meta.relative_path[i], "video": am.video[i], "fold": fold, "true_class": int(am.y[i]),
                              "attribution_reference": "runner_up_class_median", **ev})
            for k, pid in enumerate(pro):
                row = len(real) + k; r = P.loc[P.probe_id == pid].iloc[0]; x = X[row]; p = model.proba(x[None])[0]; y2 = int(np.argsort(-p)[1])
                # predicates of the edited pose: re-apply the edit on the raw keypoints (same primitives as amrita_probes.py)
                from ivge.pose_edit import class_targets, move_arm, move_head
                tg = class_targets(sf.raw["body"], sf.y, tr)[int(r.target_class)]; i = int(r.sample_index)
                b0, f0, h0 = am.raw["body"][i], am.raw["face"][i], am.raw["hands"][i]
                if r.edit == "move_head": b1, f1, _ = move_head(b0, f0, tg)
                else: b1, _, _ = move_arm(b0, h0, r.edit.split("_")[1], tg); f1 = f0
                ev = evidence_from_x(x, predicates(b1[None], f1[None]).iloc[0], am.raw["quality"][i], model, groups, by_class, ver.ref[f"class_{y2}"], pdf_sf.iloc[tr], detc)
                assert ev["prediction"]["class_id"] == int(r.new_pred) and ev["runner_up"]["class_id"] == y2
                items.append({"probe_id": row, "sample_index": None, "amrita_index": i, "image": am.meta.relative_path[i], "video": am.video[i], "fold": fold, "true_class": int(am.y[i]),
                              "attribution_reference": "runner_up_class_median", **ev,
                              "probe_truth": {"edit": r.edit, "known_cause": r.known_cause.split(";"), "source_pred": int(r.source_pred), "target_class": int(r.target_class), "source_probe_id": int(pid)}})
            with open(d / "evidence.jsonl", "w") as f:
                for ev in items: f.write(json.dumps(ev) + "\n")
            (d / "llm").mkdir()
            with open(d / "llm" / "template.jsonl", "w") as f:
                for ev in items:
                    p_ = claims_for(ev); f.write(json.dumps({"key": str(ev["probe_id"]), "model": "template_top3", "raw": json.dumps(p_), "parsed": p_, "error": None, "latency_s": 0.0}) + "\n")
            print(name, len(real), len(pro), flush=True)

if __name__ == "__main__":
    main()
