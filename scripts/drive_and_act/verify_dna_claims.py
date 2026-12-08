#!/usr/bin/env python3
"""Verify Drive&Act claims (prompt d1, or template claims) against the frozen classifier. A claim is about a body-part group over
the whole clip or in one third (cell = group or group@window). Narration (agreement with the evidence the LLM saw) and the model check
(intervention on that cell, reference = runner-up class median of training participants) are scored separately, as for State Farm.
Writes <out>/claims.csv, items.csv, summary.json. Usage: verify_dna_claims.py --evidence E --llm L --out DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna
from ivge.linear import PortableLogReg, PortableMLP
from ivge.verify import Verifier
EPS = 0.05

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", type=Path, required=True); ap.add_argument("--llm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    evs = {};
    for l in a.evidence.read_text().splitlines():
        e = json.loads(l); evs[str(e.get("probe_id", e["sample_index"]))] = e
    first = next(iter(evs.values())); s = first["split"]; meta = json.loads((a.evidence.parent / "meta.json" if (a.evidence.parent / "meta.json").exists() else a.evidence.parent.parent / "meta.json").read_text())
    kind = meta["kind"]; M = ROOT / meta["models"] if not Path(meta["models"]).is_absolute() else Path(meta["models"])
    d = dna.load(); whole, part = dna.groups(d.fidx); y = d.meta.y.to_numpy(); tr = np.flatnonzero(d.meta[f"split{s}"] == "train")
    model = (PortableLogReg if kind == "logreg" else PortableMLP).load(M / f"{kind}_split{s}.npz")
    cells = {**whole, **part}; ver = Verifier(model, d.x[tr], y[tr], cells, n_null=50, seed=11)
    X = None
    if "probe_id" in first:
        P = ROOT / meta["probes"] if not Path(meta["probes"]).is_absolute() else Path(meta["probes"]); X = np.load(P / "probe_x.npz")["x"]
    crows, irows = [], []
    for l in a.llm.read_text().splitlines():
        rec = json.loads(l); ev = evs[rec["key"]]; x = X[ev["probe_id"]] if X is not None else d.x[ev["sample_index"]]
        yh, y2 = ev["prediction"]["class_id"], ev["runner_up"]["class_id"]; pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]; ref = f"class_{y2}"
        gmap = {g["group"]: g for g in ev["groups"]}; truth = ev.get("probe_truth"); mine = []
        for j, c in enumerate((rec["parsed"] or {}).get("claims", [])):
            g = c["group"]; w = c.get("window", "whole_clip")
            if "claim_type" in c:
                basis = "not_detected" if c["claim_type"] == "not_detected" else "detected_keypoints"; sign = 0 if basis == "not_detected" else (1 if c["claim_type"] == "supports_prediction" else -1)
            else:
                basis = c.get("basis", "detected_keypoints"); tw = c.get("toward_class"); sign = 1 if tw == pn else -1 if tw == rn else 0  # d0 has no basis field
            kind_c = {"detected_keypoints": "support", "missing_detection": "absence", "not_detected": "not_detected"}[basis]
            if kind_c != "not_detected" and sign == 0: kind_c = "invalid"
            cell = g if w == "whole_clip" else f"{g}@{w}"; det = gmap[g]["detected_fraction"] >= 0.5; err = []
            row = {"key": rec["key"], "claim_no": j, "kind": kind_c, "sign": sign, "group": g, "window": w, "cell": cell, "text": c.get("text", ""), "group_detected": det,
                   "tier": "", "effect": np.nan, "evidence_value": np.nan, "narration": "", "evidence_intervention_disagree": False}
            if kind_c == "not_detected":
                row["tier"] = "key" if not det else "contradicted"; err += [] if not det else ["H2b_not_detected_but_detected"]
            elif kind_c == "invalid":
                row["tier"] = "invalid"; err.append("H4_no_direction")
            else:
                if kind_c == "support":
                    row["evidence_value"] = gmap[g]["contribution_to_prediction_vs_runner_up"] if w == "whole_clip" else gmap[g]["contribution_by_window"][w]
                    if not det: row["tier"] = "undetected"; err.append("H2_keypoint_claim_on_undetected_part")
                    else: t = ver.test(x, cell, yh, y2, reference=ref, sign=sign); row.update(tier=t.tier, effect=t.effect)
                else:
                    row["evidence_value"] = gmap[g]["contribution_from_missing_detections"]
                    t = ver.test_absence(x, g, yh, y2, reference=ref, sign=sign); row.update(tier=t.tier, effect=t.effect)
                    if t.status == "nothing_missing": err.append("H2c_absence_claim_but_nothing_missing")
                v = sign * row["evidence_value"]
                row["narration"] = "consistent" if v >= EPS else "contradicts_evidence" if v <= -EPS else "near_zero_evidence"
                if row["narration"] == "contradicts_evidence": err.append("H3_contradicts_evidence")
                row["evidence_intervention_disagree"] = bool(v >= ver.delta_min and row["tier"] in ("contradicted", "negligible"))
                if "contribution" in c and not np.isclose(float(c["contribution"]), row["evidence_value"], atol=0.011): err.append("H5_value_copy_error")
            row["error_type"] = ";".join(err); crows.append(row); mine.append(row)
        item = {"key": rec["key"], "split": s, "clf": kind, "participant": ev["participant"], "parse_ok": rec["parsed"] is not None, "latency_s": rec.get("latency_s"),
                "n_claims": len(mine), "n_errors": sum(bool(r["error_type"]) for r in mine)}
        if truth:
            sup = [r for r in mine if r["kind"] == "support" and r["sign"] == 1]
            item.update(probe_id=ev["probe_id"], edit_group=truth["edit_group"], edit_window=truth["edit_window"], known_cause=truth["known_cause"],
                        names_cause_group=any(r["group"] == truth["edit_group"] for r in sup), first_claim_group_is_cause=bool(sup) and sup[0]["group"] == truth["edit_group"],
                        names_cause_cell=(any(r["cell"] == truth["known_cause"] for r in sup) if truth["edit_window"] != "whole" else np.nan))
        irows.append(item)
    C, I = pd.DataFrame(crows), pd.DataFrame(irows); C.to_csv(a.out / "claims.csv", index=False); I.to_csv(a.out / "items.csv", index=False)
    S = C[C.kind == "support"]
    summ = {"items": len(I), "parse_ok": float(I.parse_ok.mean()), "claims_per_item": float(I.n_claims.mean()), "claims_with_error": float((C.error_type != "").mean()),
            "window_claims": float((C.window != "whole_clip").mean()), "support_tier": S.tier.value_counts(normalize=True).round(3).to_dict(),
            "items_fully_correct": float(((I.parse_ok) & (I.n_errors == 0)).mean())}
    if "edit_group" in I: summ.update({k: float(I[k].mean()) for k in ["names_cause_group", "first_claim_group_is_cause", "names_cause_cell"]})
    (a.out / "summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ))

if __name__ == "__main__":
    main()
