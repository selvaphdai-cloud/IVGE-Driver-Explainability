#!/usr/bin/env python3
"""Non-LLM baseline in the same JSONL format as llm_generate_claims.py: claims written by a fixed template from
the attribution evidence (top groups by absolute contribution, sign gives the claim type; undetected groups with a
missingness effect get 'not_detected')."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def claims_for(ev, k=3):
    cl = []
    gs = [g for g in ev["groups"] if g["detected_fraction"] >= 0.5]
    for g in sorted(gs, key=lambda g: -abs(g["contribution_to_prediction_vs_runner_up"]))[:k]:
        c = g["contribution_to_prediction_vs_runner_up"]
        cl.append({"claim_type": "supports_prediction" if c > 0 else "supports_runner_up", "group": g["group"], "evidence_ids": [g["id"]],
                   "text": f"The {g['group'].replace('_', ' ')} pushes towards {'the predicted class' if c > 0 else 'the runner-up'} (contribution {c:+.2f})."})
    miss = [g for g in ev["groups"] if g["detected_fraction"] < 0.5 and abs(g["contribution_from_missing_detections"]) > 0.5]
    for g in sorted(miss, key=lambda g: -abs(g["contribution_from_missing_detections"]))[:2]:
        cl.append({"claim_type": "not_detected", "group": g["group"], "evidence_ids": [g["id"]], "text": f"The {g['group'].replace('_', ' ')} was not detected."})
    return {"claims": cl[:5], "summary": " ".join(c["text"] for c in cl[:5])}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True); assert not a.out.exists()
    with open(a.out, "w") as f:
        for l in a.evidence.read_text().splitlines():
            ev = json.loads(l); key = str(ev.get("probe_id", ev["sample_index"])); p = claims_for(ev)
            f.write(json.dumps({"key": key, "model": "template_top3", "raw": json.dumps(p), "parsed": p, "error": None, "latency_s": 0.0}) + "\n")

if __name__ == "__main__":
    main()
