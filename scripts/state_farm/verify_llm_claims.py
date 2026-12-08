#!/usr/bin/env python3
"""Verify every claim in an LLM (or template) output file against the frozen classifier, and score errors.
Two questions are kept apart for every claim:
  narration - does the claim agree with the evidence the LLM was given?   (an LLM error if not: H3)
  model     - does the claim survive intervention on the classifier?     (tier: key | supported | negligible | contradicted)
A claim that agrees with the evidence but fails the intervention is an evidence/attribution failure, not an LLM error.
Handles prompt v1 (claim_type) and v2 (basis + toward_class). For probe evidence, also scores the known cause.
Usage: verify_llm_claims.py --evidence E.jsonl --llm L.jsonl --models M --out DIR [--probes PROBE_DIR]"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.state_farm import load, get_groups, CLASS_NAMES
from ivge.linear import load_model
from ivge.verify import Verifier

# Objects that are NOT part of the class vocabulary (class names already contain phone, radio, makeup, passenger), so a
# mention means the LLM described something the keypoint classifier cannot see.
OBJECT_WORDS = re.compile(r"\b(bottle|cup|mug|can|coffee|water|wheel|steering|cigarette|mirror|food|laptop|book|seat ?belt|window|dashboard|screen|glass(es)?|sunglasses|hat|comb|brush|lipstick)s?\b", re.I)
CLASS_RE = re.compile("|".join(sorted((re.escape(n) for n in CLASS_NAMES.values()), key=len, reverse=True)), re.I)
NARRATION_EPS = 0.05  # evidence values with |v| below this are treated as 'near zero'

def normalise(c, pred_name, run_name):
    """(kind, sign): kind in support | absence | not_detected | invalid; sign +1 toward prediction, -1 toward runner-up."""
    if "claim_type" in c:
        t = c["claim_type"]
        return ("not_detected", 0) if t == "not_detected" else ("support", 1 if t == "supports_prediction" else -1)
    basis, tw = c.get("basis"), c.get("toward_class")
    if basis == "not_detected":
        return "not_detected", 0
    sign = 1 if tw == pred_name else -1 if tw == run_name else 0
    return ("invalid", 0) if sign == 0 else ("support" if basis == "detected_keypoints" else "absence", sign)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group-set", choices=["v2", "v3"], default="v3")
    ap.add_argument("--evidence", type=Path, required=True); ap.add_argument("--llm", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--probes", type=Path)
    ap.add_argument("--fold", type=int, default=None, help="default: the fold stored in the evidence file")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    folds = {json.loads(l)["fold"] for l in a.evidence.read_text().splitlines() if l.strip()}
    assert len(folds) == 1, f"evidence mixes folds {folds}"
    if a.fold is None: a.fold = folds.pop()
    else: assert a.fold in folds, f"--fold {a.fold} but evidence is fold {folds}"
    sf = load(); groups, detc = get_groups(sf.names, a.group_set); model = load_model(a.models, a.fold)
    tr = np.flatnonzero(sf.folds.fold.to_numpy() != a.fold)
    ver = Verifier(model, sf.x[tr], sf.y[tr], groups, n_null=50, seed=11, detection_cols=detc)
    X = np.load(a.probes / "probe_x.npz")["x"] if a.probes else None
    evs = {}
    for l in a.evidence.read_text().splitlines():
        ev = json.loads(l); evs[str(ev.get("probe_id", ev["sample_index"]))] = ev
    crows, irows = [], []
    for l in a.llm.read_text().splitlines():
        rec = json.loads(l); ev = evs[rec["key"]]
        x = X[ev["probe_id"]] if "probe_id" in ev else sf.x[ev["sample_index"]]
        yh, y2 = ev["prediction"]["class_id"], ev["runner_up"]["class_id"]; pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]
        refname = f"class_{y2}" if ev.get("attribution_reference") == "runner_up_class_median" else "population"  # match the evidence
        gmap = {g["group"]: g for g in ev["groups"]}; detected = {k: v["detected_fraction"] >= 0.5 for k, v in gmap.items()}
        pids = {p["id"]: p for p in ev["predicates"]}; gids = {v["id"] for v in gmap.values()}
        truth = ev.get("probe_truth")
        item = {"key": rec["key"], "model": rec["model"], "prompt": rec.get("prompt", "v1"), "parse_ok": rec["parsed"] is not None, "error": rec.get("error"),
                "latency_s": rec.get("latency_s"), "output_tokens": rec.get("output_tokens")}
        claims = (rec["parsed"] or {}).get("claims", []); mine = []
        for j, c in enumerate(claims):
            g = c["group"]; ids = c.get("evidence_ids", []); text = c.get("text", "")
            kind, sign = normalise(c, pn, rn)
            toward = pn if sign == 1 else rn if sign == -1 else None; other = rn if sign == 1 else pn if sign == -1 else None
            row = {"key": rec["key"], "claim_no": j, "kind": kind, "sign": sign, "group": g, "text": text,
                   "invalid_ids": sum(i not in pids and i not in gids for i in ids),
                   "citation_mismatch": sum((i in pids and pids[i]["group"] != g) or (i in gids and gmap[g]["id"] != i) for i in ids),
                   "object_mention": bool(OBJECT_WORDS.search(CLASS_RE.sub(" ", text))),
                   "text_field_conflict": bool(other and other.lower() in text.lower() and toward.lower() not in text.lower()),
                   "group_detected": detected[g], "status": "", "tier": "", "effect": np.nan, "null_percentile": np.nan,
                   "evidence_value": np.nan, "narration": "", "evidence_intervention_disagree": False}
            err = []
            if kind == "not_detected":
                ok = not detected[g]; row.update(status="correct" if ok else "wrong", tier="key" if ok else "contradicted")
                if not ok: err.append("H2b_not_detected_but_detected")
            elif kind == "invalid":
                row.update(status="invalid", tier="invalid"); err.append("H4_no_direction")
            else:
                if kind == "support":
                    row["evidence_value"] = gmap[g]["contribution_to_prediction_vs_runner_up"]
                    if not detected[g]:
                        row.update(status="undetected", tier="undetected"); err.append("H2_keypoint_claim_on_undetected_part")
                    else:
                        t = ver.test(x, g, yh, y2, reference=refname, sign=sign); row.update(status=t.status, tier=t.tier, effect=t.effect, null_percentile=t.null_percentile)
                else:
                    row["evidence_value"] = gmap[g]["contribution_from_missing_detections"]
                    t = ver.test_absence(x, g, yh, y2, reference=refname, sign=sign); row.update(status=t.status, tier=t.tier, effect=t.effect)
                    if t.status == "nothing_missing": err.append("H2c_absence_claim_but_nothing_missing")
                if "contribution" in c:  # prompt v3: the model copies the evidence value it relies on
                    row["cited_value"] = c["contribution"]
                    if not np.isclose(float(c["contribution"]), row["evidence_value"], atol=0.011): err.append("H5_value_copy_error")
                v = sign * row["evidence_value"]
                row["narration"] = "consistent" if v >= NARRATION_EPS else "contradicts_evidence" if v <= -NARRATION_EPS else "near_zero_evidence"
                if row["narration"] == "contradicts_evidence": err.append("H3_contradicts_evidence")
                # the evidence says the group matters (>= delta_min in the claimed direction) but the intervention does not confirm it
                row["evidence_intervention_disagree"] = bool(v >= ver.delta_min and row["tier"] in ("contradicted", "negligible"))
            if row["invalid_ids"]: err.append("H1_invalid_evidence_id")
            row["error_type"] = ";".join(err); crows.append(row); mine.append(row)
        sup = [r for r in mine if r["kind"] == "support" and r["sign"] == 1]
        item.update(n_claims=len(mine), n_key_support=sum(r["kind"] == "support" and r["tier"] == "key" for r in mine),
                    n_errors=sum(bool(r["error_type"]) for r in mine))
        if truth:
            cause = set(truth["known_cause"]); sup_k = [r for r in sup if r["tier"] == "key"]; sup_s = [r for r in sup if r["tier"] in ("key", "supported")]
            item.update(edit=truth["edit"], unverified_names_cause=any(r["group"] in cause for r in sup),
                        unverified_first_claim_is_cause=bool(sup) and sup[0]["group"] in cause,
                        unverified_cause_precision=np.mean([r["group"] in cause for r in sup]) if sup else np.nan,
                        verified_names_cause=any(r["group"] in cause for r in sup_k),
                        verified_cause_precision=np.mean([r["group"] in cause for r in sup_k]) if sup_k else np.nan,
                        supported_names_cause=any(r["group"] in cause for r in sup_s),
                        supported_cause_precision=np.mean([r["group"] in cause for r in sup_s]) if sup_s else np.nan)
        irows.append(item)
    C, I = pd.DataFrame(crows), pd.DataFrame(irows); C.to_csv(a.out / "claims.csv", index=False); I.to_csv(a.out / "items.csv", index=False)
    S = C[C.kind == "support"]; A = C[C.kind == "absence"]; N = C[C.kind.isin(["support", "absence"])]
    rate = lambda k: float(C.error_type.str.contains(k).mean()) if len(C) else None
    summ = {"items": int(len(I)), "parse_ok_rate": float(I.parse_ok.mean()), "claims": int(len(C)), "claims_per_item": float(I.n_claims.mean()),
            "claim_kinds": C.kind.value_counts().to_dict(),
            "support_claim_tier": S.tier.value_counts(normalize=True).round(3).to_dict(),
            "absence_claim_tier": A.tier.value_counts(normalize=True).round(3).to_dict(),
            "not_detected_claims_correct": float((C[C.kind == "not_detected"].status == "correct").mean()) if (C.kind == "not_detected").any() else None,
            "narration": N.narration.value_counts(normalize=True).round(3).to_dict(),
            "evidence_intervention_disagree_among_consistent_support": float(S[S.narration == "consistent"].evidence_intervention_disagree.mean()) if (S.narration == "consistent").any() else None,
            "error_rates_per_claim": {k: rate(k) for k in ["H1_", "H2_", "H2b_", "H2c_", "H3_", "H4_", "H5_"]},
            "claims_with_any_error": float((C.error_type != "").mean()),
            "text_field_conflict_rate": float(C.text_field_conflict.mean()), "object_mention_rate": float(C.object_mention.mean()),
            "citation_mismatch_rate": float((C.citation_mismatch > 0).mean()),
            "items_with_key_support_claim": float((I.n_key_support > 0).mean()), "items_without_error": float((I.n_errors == 0).mean())}
    if "edit" in I:
        summ["probe_cause"] = {k: float(I[k].mean()) for k in ["unverified_names_cause", "unverified_first_claim_is_cause", "unverified_cause_precision",
                                                                "verified_names_cause", "verified_cause_precision", "supported_names_cause", "supported_cause_precision"]}
    (a.out / "summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))

if __name__ == "__main__":
    main()
