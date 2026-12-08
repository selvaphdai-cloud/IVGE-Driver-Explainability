#!/usr/bin/env python3
"""Run on the computer that hosts Ollama (see docs/LLM_SETUP.md). Asks a local Ollama model to explain each prediction as typed, atomic
claims in schema-constrained JSON, from the KG-NAR evidence files. The model never sees the image, the true
label, the driver ID or the known cause of a probe. Resumable: items already in --out are skipped.

Example:
  python scripts/llm/llm_generate_claims.py --evidence results/<run>/evidence.jsonl --model qwen3.5:9b \
      --out results/<run>/llm/qwen3.5_9b.jsonl --limit 20
"""
from __future__ import annotations
import argparse, json, platform, sys, time
from datetime import datetime
from pathlib import Path

GROUPS = ["head_pose_points", "face_mesh", "right_arm", "right_hand_landmarks", "left_arm", "left_hand_landmarks", "shoulders", "image_quality_flags"]
SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "maxItems": 5, "items": {"type": "object", "properties": {
            "claim_type": {"type": "string", "enum": ["supports_prediction", "supports_runner_up", "not_detected"]},
            "group": {"type": "string", "enum": GROUPS},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"}},
            "required": ["claim_type", "group", "evidence_ids", "text"]}},
        "summary": {"type": "string"}},
    "required": ["claims", "summary"]}

SYSTEM = """You explain one prediction of a driver-behaviour classifier. The classifier sees only body keypoints \
detected in one still image; it does not see objects, the scene or the driver's intentions.
You receive evidence computed from the classifier. Return JSON with up to 5 claims and a summary.
Rules:
1. Use only the evidence given. Do not mention objects (phones, bottles, radios), intentions or anything not in the evidence.
2. Each claim is about exactly one body-part group from the evidence and cites the IDs (G1..G8, P1..P13) it relies on.
3. claim_type "supports_prediction": this group pushes the classifier towards the predicted class rather than the runner-up. \
"supports_runner_up": this group pushes towards the runner-up instead. "not_detected": this group was not detected.
4. Contribution values are relative to a typical training pose: positive pushes towards the predicted class, negative towards the runner-up. \
contribution_from_missing_detections is the effect of a part being undetected.
5. Never claim that a group with detected_fraction below 0.5 supports anything; you may only say it was not detected.
6. Each claim text has at most 30 words and plain language. The summary has at most 60 words and repeats only what the claims say."""

# Prompt v2 (after the 28 Nov pilot): the model names the class each group pushes toward (per-item enum) instead of
# an abstract 'supports_prediction', may cite missing detections as a reason, and is told not to pad to five claims.
SYSTEM_V2 = """You explain one prediction of a driver-behaviour classifier. The classifier sees only body keypoints \
detected in one still image; it does not see objects, the scene or the driver's intentions.
You receive evidence computed from the classifier for its predicted class and its runner-up class. Return JSON with 1 to 5 claims and a summary.
Rules:
1. Use only the evidence. Do not describe objects, the scene or intentions; you may use the two class names exactly as given.
2. Each claim is about one body-part group and cites the evidence IDs (G1..G8, P1..P13) it relies on.
3. basis "detected_keypoints": the group's detected keypoints push the classifier toward toward_class. Read the group's \
contribution_to_prediction_vs_runner_up: positive means toward the predicted class, negative means toward the runner-up.
   basis "missing_detection": the group's missing detections push toward toward_class. Read contribution_from_missing_detections, same sign convention.
   basis "not_detected": the group was not detected; set toward_class to "neither".
4. Use basis "detected_keypoints" only for groups with detected_fraction of at least 0.5.
5. Give only the claims that matter for this prediction, largest contributions first. Do not add claims just to reach five.
6. The claim text must agree with toward_class. Each claim text has at most 30 words; the summary has at most 60 words and repeats only what the claims say."""

def schema_v2(ev: dict) -> dict:
    names = [ev["prediction"]["name"], ev["runner_up"]["name"], "neither"]
    return {"type": "object", "properties": {
        "claims": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "object", "properties": {
            "group": {"type": "string", "enum": GROUPS},
            "basis": {"type": "string", "enum": ["detected_keypoints", "missing_detection", "not_detected"]},
            "toward_class": {"type": "string", "enum": names},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"}},
            "required": ["group", "basis", "toward_class", "evidence_ids", "text"]}},
        "summary": {"type": "string"}}, "required": ["claims", "summary"]}

# Prompt v3 (after the v2 pilot): v2 made the model label 93% of directional claims "toward the predicted class",
# including 35 claims whose evidence was negative. v3 states each group's direction as a class name in the input
# (derived only from the sign of the same evidence values), asks the model to copy the value before naming the class,
# and allows "neither" only for undetected groups.
NEG = 0.05
SYSTEM_V3 = """You explain one prediction of a driver-behaviour classifier. The classifier sees only body keypoints \
detected in one still image; it does not see objects, the scene or the driver's intentions.
You receive evidence computed from the classifier for its predicted class and its runner-up class. Return JSON with 1 to 5 claims and a summary.
Rules:
1. Use only the evidence. Do not describe objects, the scene or intentions; you may use the two class names exactly as given.
2. Each claim is about one body-part group and cites the evidence IDs (G1..G8, P1..P13) it relies on.
3. Each group states which class its detected keypoints push toward (detected_keypoints_push_toward) and which class its \
missing detections push toward (missing_detections_push_toward). For a claim with basis "detected_keypoints", copy \
contribution_to_prediction_vs_runner_up into "contribution" and detected_keypoints_push_toward into "toward_class". For basis \
"missing_detection", copy contribution_from_missing_detections and missing_detections_push_toward. For basis "not_detected", \
use contribution 0 and toward_class "neither".
4. Make no claim for a direction marked "negligible". Use basis "detected_keypoints" only for groups with detected_fraction of at least 0.5.
5. Give only the claims that matter, largest absolute contributions first. Do not add claims just to reach five.
6. The claim text must name the same class as toward_class. Each claim text has at most 30 words; the summary has at most 60 words and repeats only what the claims say."""

def _toward(v, ev, nothing="negligible"):
    if v is None or abs(v) < NEG:
        return nothing
    return ev["prediction"]["name"] if v > 0 else ev["runner_up"]["name"]

def llm_input_v3(ev: dict) -> dict:
    out = {k: ev[k] for k in ALLOWED_KEYS}
    out["groups"] = [dict(g, detected_keypoints_push_toward=_toward(g["contribution_to_prediction_vs_runner_up"], ev) if g["detected_fraction"] >= 0.5 else "not detected",
                          missing_detections_push_toward=_toward(g["contribution_from_missing_detections"], ev)) for g in ev["groups"]]
    return out

def schema_v3(ev: dict) -> dict:
    names = [ev["prediction"]["name"], ev["runner_up"]["name"], "neither"]
    return {"type": "object", "properties": {
        "claims": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "object", "properties": {
            "group": {"type": "string", "enum": GROUPS},
            "basis": {"type": "string", "enum": ["detected_keypoints", "missing_detection", "not_detected"]},
            "contribution": {"type": "number"},
            "toward_class": {"type": "string", "enum": names},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"}},
            "required": ["group", "basis", "contribution", "toward_class", "evidence_ids", "text"]}},
        "summary": {"type": "string"}}, "required": ["claims", "summary"]}

# Prompt v4 (1 Dec): for contrastive evidence v4, contributions compare the driver's pose with the typical pose of the
# runner-up class. Identical to v3 apart from this one added sentence.
SYSTEM_V4 = SYSTEM_V3.replace("You receive evidence computed from the classifier for its predicted class and its runner-up class.",
    "You receive evidence computed from the classifier for its predicted class and its runner-up class. Each contribution compares "
    "the driver's detected pose with the typical pose of the runner-up class: it says how much that body part makes this image look "
    "like the predicted class rather than the runner-up.")
assert SYSTEM_V4 != SYSTEM_V3
# Prompt d1 (3 Dec): Drive&Act. Same design as v4 (contrastive evidence, direction given as a class name, value copied first),
# adapted to 3D upper-body keypoints over a 3-second clip with optional claims about one part of the clip.
DNA_GROUPS = ["head", "torso", "right_arm", "left_arm"]; DNA_WINDOWS = ["start", "middle", "end"]
SYSTEM_D1 = """You explain one prediction of a driver-activity classifier. The classifier sees only the driver's 3D upper-body \
keypoints over a 3-second clip, split into three parts (start, middle, end); it does not see objects, the car interior or the driver's intentions.
You receive evidence computed from the classifier for its predicted activity and its runner-up activity. Each contribution compares the \
driver's movement with the typical movement for the runner-up activity: it says how much that body part (over the whole clip, or in one \
part of the clip) makes this clip look like the predicted activity rather than the runner-up. Return JSON with 1 to 5 claims and a summary.
Rules:
1. Use only the evidence. Do not describe objects, the car interior or intentions; you may use the two activity names exactly as given.
2. Each claim is about one body-part group, either over the whole clip or in one part (start, middle or end), and cites the evidence IDs (G1..G4, P1..P12) it relies on.
3. Each group states which activity its detected keypoints push toward over the whole clip (detected_keypoints_push_toward) and in each part \
(push_toward_by_window), and which activity its missing detections push toward (missing_detections_push_toward). For a whole-clip claim with \
basis "detected_keypoints", copy contribution_to_prediction_vs_runner_up into "contribution" and detected_keypoints_push_toward into "toward_class". \
For a claim about one part, copy that part's value from contribution_by_window and from push_toward_by_window. For basis "missing_detection", use \
window "whole_clip" and copy contribution_from_missing_detections and missing_detections_push_toward. For basis "not_detected", use contribution 0, \
window "whole_clip" and toward_class "neither".
4. Make no claim for a direction marked "negligible". Use basis "detected_keypoints" only for groups with detected_fraction of at least 0.5.
5. Give only the claims that matter, largest absolute contributions first. Do not add claims just to reach five.
6. The claim text must name the same activity as toward_class. Each claim text has at most 30 words; the summary has at most 60 words and repeats only what the claims say."""

def llm_input_d1(ev: dict) -> dict:
    out = {k: ev[k] for k in ("prediction", "runner_up")}
    out["groups"] = [dict(g, detected_keypoints_push_toward=_toward(g["contribution_to_prediction_vs_runner_up"], ev) if g["detected_fraction"] >= 0.5 else "not detected",
                          push_toward_by_window={w: _toward(v, ev) for w, v in g["contribution_by_window"].items()},
                          missing_detections_push_toward=_toward(g["contribution_from_missing_detections"], ev)) for g in ev["groups"]]
    out["predicates"] = ev["predicates"]
    return out

def schema_d1(ev: dict) -> dict:
    names = [ev["prediction"]["name"], ev["runner_up"]["name"], "neither"]
    return {"type": "object", "properties": {
        "claims": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "object", "properties": {
            "group": {"type": "string", "enum": DNA_GROUPS},
            "window": {"type": "string", "enum": ["whole_clip"] + DNA_WINDOWS},
            "basis": {"type": "string", "enum": ["detected_keypoints", "missing_detection", "not_detected"]},
            "contribution": {"type": "number"},
            "toward_class": {"type": "string", "enum": names},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"}},
            "required": ["group", "window", "basis", "contribution", "toward_class", "evidence_ids", "text"]}},
        "summary": {"type": "string"}}, "required": ["claims", "summary"]}

# Prompt d0 (4 Dec): keypoints-only baseline for Drive&Act. The LLM gets the prediction, the runner-up and the pose predicates per
# third of the clip (with class-typical values), but no model evidence (no contributions, no directions). It must say which body
# parts make the clip look like the predicted activity rather than the runner-up. Claims are checked by the same interventions.
SYSTEM_D0 = """You explain one prediction of a driver-activity classifier. The classifier sees only the driver's 3D upper-body \
keypoints over a 3-second clip, split into three parts (start, middle, end); it does not see objects, the car interior or the driver's intentions.
You receive the predicted activity, the runner-up activity, and measurements of the driver's pose in each part of the clip, with the typical \
values for both activities. You do not receive any information about how the classifier weighs them. Return JSON with 1 to 5 claims and a summary.
Rules:
1. Use only the measurements given. Do not describe objects, the car interior or intentions; you may use the two activity names exactly as given.
2. Each claim says which activity one body-part group (head, torso, right_arm or left_arm) makes the clip look like, over the whole clip or in one \
part (start, middle or end), and cites the measurement IDs (P1..P12) it relies on.
3. Give only the claims you consider most important, most important first. Do not add claims just to reach five.
4. The claim text must name the same activity as toward_class. Each claim text has at most 30 words; the summary has at most 60 words and repeats only what the claims say."""

def llm_input_d0(ev: dict) -> dict:
    return {"prediction": ev["prediction"], "runner_up": ev["runner_up"], "predicates": ev["predicates"]}

def schema_d0(ev: dict) -> dict:
    names = [ev["prediction"]["name"], ev["runner_up"]["name"]]
    return {"type": "object", "properties": {
        "claims": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "object", "properties": {
            "group": {"type": "string", "enum": DNA_GROUPS},
            "window": {"type": "string", "enum": ["whole_clip"] + DNA_WINDOWS},
            "toward_class": {"type": "string", "enum": names},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"}},
            "required": ["group", "window", "toward_class", "evidence_ids", "text"]}},
        "summary": {"type": "string"}}, "required": ["claims", "summary"]}

PROMPTS = {"v1": (SYSTEM, lambda ev: SCHEMA), "v2": (SYSTEM_V2, schema_v2), "v3": (SYSTEM_V3, schema_v3), "v4": (SYSTEM_V4, schema_v3), "d1": (SYSTEM_D1, schema_d1),
           "d0": (SYSTEM_D0, schema_d0)}
INPUTS = {"v1": lambda ev: llm_input(ev), "v2": lambda ev: llm_input(ev), "v3": lambda ev: llm_input_v3(ev), "v4": lambda ev: llm_input_v3(ev), "d1": lambda ev: llm_input_d1(ev), "d0": lambda ev: llm_input_d0(ev)}

ALLOWED_KEYS = ("prediction", "runner_up", "detection", "groups", "predicates")
# Output cap added 29 Nov 2026 after qwen2.5:7b looped inside the evidence_ids array until Ollama's default limit
# (81,920 tokens, about 50 min per call). Runs before that had no cap; their longest output was far below it, so the cap
# changes nothing for them. A call that hits the cap ends as invalid JSON and counts as a format failure.
NUM_PREDICT = 2000
# Models that cannot switch reasoning off (gpt-oss) still reason with think=False and spent the whole 2000-token budget
# on hidden reasoning, returning empty content (29 Nov). They run with think="low" and a larger budget instead.
ALWAYS_THINK = ("gpt-oss",)
NUM_PREDICT_THINKING = 8000

def llm_input(ev: dict) -> dict:
    return {k: ev[k] for k in ALLOWED_KEYS}

def call(client, model, ev, seed, think, prompt="v2"):
    system, schema = PROMPTS[prompt]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(INPUTS[prompt](ev), separators=(",", ":"))}]
    if think is False and model.startswith(ALWAYS_THINK):
        think = "low"
    budget = NUM_PREDICT if think is False else NUM_PREDICT_THINKING
    kw = dict(model=model, messages=msgs, format=schema(ev), options={"temperature": 0, "seed": seed, "num_ctx": 16384 if think is not False else 8192, "num_predict": budget})
    mode = think
    try:
        r = client.chat(**kw, think=think)
    except Exception as exc:  # some models cannot switch thinking off; fall back to the lowest level
        if think is False:
            mode = "low"; kw["options"]["num_predict"] = NUM_PREDICT_THINKING; kw["options"]["num_ctx"] = 16384
            r = client.chat(**kw, think="low")
        else:
            raise exc
    return r, mode

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", type=Path, required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--think", choices=["off", "on"], default="off"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--order-seed", type=int, default=0); ap.add_argument("--prompt", choices=["v1", "v2", "v3", "v4", "d1", "d0"], default="v3")
    a = ap.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in a.evidence.read_text().splitlines() if l.strip()]
    key = lambda ev: str(ev.get("probe_id", ev["sample_index"]))
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    # Fixed shuffled order, so a --limit pilot is a mix of classes and reruns continue in the same order.
    import random
    random.Random(a.order_seed).shuffle(items)
    todo = [ev for ev in items if key(ev) not in done][: a.limit]
    if a.dry_run:
        system, schema = PROMPTS[a.prompt]
        print(system); print(json.dumps(INPUTS[a.prompt](todo[0]), indent=1)[:4000]); print(json.dumps(schema(todo[0]))); return
    import ollama
    client = ollama.Client()
    digest = next((m.digest for m in client.list().models if m.model in (a.model, a.model + ":latest")), None)
    meta = a.out.with_suffix(".run.json")
    if not meta.exists():
        meta.write_text(json.dumps({"model": a.model, "digest": digest, "seed": a.seed, "order_seed": a.order_seed, "think": a.think, "prompt_version": a.prompt, "system_prompt": PROMPTS[a.prompt][0],
                                    "schema_example": PROMPTS[a.prompt][1](todo[0]) if todo else None,
                                    "started": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version()}, indent=2))
    think = a.think == "on"
    print(f"{len(todo)} items to run with {a.model} (digest {digest}); {len(done)} already done", flush=True)
    with open(a.out, "a") as f:
        for n, ev in enumerate(todo, 1):
            t0 = time.perf_counter(); err = None; parsed = None; mode = think
            try:
                r, mode = call(client, a.model, ev, a.seed, think, a.prompt); raw = r.message.content
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    err = f"json: {exc}"
                rec = {"key": key(ev), "model": a.model, "prompt": a.prompt, "num_predict": NUM_PREDICT if mode is False else NUM_PREDICT_THINKING,
                       "think_mode": mode, "thinking_chars": len(getattr(r.message, "thinking", None) or ""), "raw": raw, "parsed": parsed, "error": err,
                       "latency_s": time.perf_counter() - t0, "prompt_tokens": getattr(r, "prompt_eval_count", None),
                       "output_tokens": getattr(r, "eval_count", None), "total_duration_ns": getattr(r, "total_duration", None)}
            except Exception as exc:  # keep going; the error is logged per item
                rec = {"key": key(ev), "model": a.model, "think_mode": mode, "raw": None, "parsed": None, "error": f"{type(exc).__name__}: {exc}",
                       "latency_s": time.perf_counter() - t0}
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} done; last latency {rec['latency_s']:.1f} s", flush=True)

if __name__ == "__main__":
    main()
