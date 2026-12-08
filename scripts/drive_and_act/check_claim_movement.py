#!/usr/bin/env python3
"""Check Drive&Act claims against the movement itself (pose measurements), with no classifier in the loop. Instead of a
human check ("does the skeleton show this?"), it applies objective tests on the values the LLM saw. Three checks per claim:
 A. cited measurement: a claim that cites a pose measurement (P id) and pushes toward a class is supported if the measured value
    (claim window; whole clip = mean of thirds) is closer to that class's typical value than to the other class's (margin tol).
 B. text statements: rule-based parse of movement statements in the claim text ("right wrist raised", "further forward than typical
    for drinking", "minimal lean", "head lowers at the end"). Comparatives are judged against the named class's typical value
    (implicit baseline = the class the claim does not push toward); change verbs against the previous third; level words against
    quartiles of the training participants (up: supported >= median, contradicted <= Q1; down: mirror; near zero: |v| vs median/Q3 of |v|).
    Negated statements are not judged.
 C. numbers: every decimal number in the text must equal a value in the evidence item (after rounding to the number's decimals).
Also joins the model check (intervention tier) from the latest verified run. Writes results/<TS>_dna_movement_check/.
Usage: check_claim_movement.py --tags qwen3.6_latest_pd1 gemma4_12b_pd1 qwen3.6_latest_pd0 template_top3"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge import dna

WINDOW_WORDS = [("start", r"\b(start|beginning|first third|early|initially|initial)\b"), ("middle", r"\b(middle|mid)\b"), ("end", r"\b(end|final|last third|ending)\b")]
CUT = re.compile(r"\b(contrasting|in contrast|contrast with|distinct from|unlike|rather than|whereas|instead of|inconsistent with|as opposed to|consistent with|"
                 r"suggesting|suggests|indicating|indicates|characteristic of|aligning|aligns|matching|matches|supporting|supports|typical of|which is|resembl\w*)\b")
NAMING = re.compile(r"\b(forward (and|or|/) sideways( displacement| leaning| lean| movement| position)?|(forward|sideways) displacement|forward position(?=[^.]{0,30}\b(speed|distance|height)\b)|(?<=height and )forward position|(?<=height, )forward position)")
DESCRIBES_CLASS = re.compile(r"^[^,;]{0,30}\b(typical|typically|(in|of|for) cls\d+)\b")
NEG = re.compile(r"\b(not|no|never|without|lack|lacks|lacking|isn't|aren't|doesn't|don't|rather than|instead of)\b")
SUBJECTS = [("arm", r"\b(wrists?|arms?|hands?|elbows?)\b"), ("head", r"\b(head|nose)\b"), ("torso", r"\b(torso|neck|lean|leans|leaning|posture|trunk|shoulders?|body)\b")]
NAMED = [("speed", "arm", r"\b(right |left )?(hand|wrist) speed\b"), ("to_head", "arm", r"\b(right |left )?wrist[- ]to[- ]head( distance)?\b"),
         ("height", "arm", r"\b(right |left )?wrist height\b"), ("forward", "arm", r"\b(right |left )?wrist forward\b"),
         ("height", "head", r"\bhead height\b"), ("turn", "head", r"\bhead turn\b"), ("forward", "torso", r"\blean[ _]forward\b"), ("sideways", "torso", r"\blean[ _]sideways\b")]
GENERIC = [("up", "cmp", r"\b(higher|greater|larger|more)\b(?=[^.;]{0,40}\bthan\b)"), ("down", "cmp", r"\b(lower|smaller|less)\b(?=[^.;]{0,40}\bthan\b)"),
           ("zero", "zero", r"\b(near[- ]zero|close to zero|negligible|minimal|about zero|nearly zero)\b"), ("up", "abs", r"\b(high|large|significant|substantial|elevated)\b"),
           ("down", "abs", r"\b(low|small|little|reduced)\b"), ("down", "chg", r"\b(drops|dropped|decreases|decreased|falls|shrinks|reduces)\b"),
           ("up", "chg", r"\b(rises|rose|increases|increased|grows)\b")]
PRE_LEVEL = [("up", "abs", r"\b(high|large|significant|substantial|increased|elevated)\s+$"), ("down", "abs", r"\b(low|small|little|reduced|minimal)\s+$")]
PATTERNS = [  # (family, direction, kind, regex); order matters: matched spans are blanked before later patterns run
 ("to_head", "down", "cmp", r"\bcloser to the (head|face|ear|mouth|nose)\b"), ("to_head", "up", "cmp", r"\b(further|farther) (away )?from the (head|face|ear|mouth|nose)\b"),
 ("to_head", "down", "abs", r"\b(near|close to|next to|by|at) the (head|face|ear|mouth|nose)\b"), ("to_head", "up", "abs", r"\baway from the (head|face)\b"),
 ("speed", "up", "cmp", r"\b(faster|more movement|more motion|higher speed|greater speed|more active)\b"), ("speed", "down", "cmp", r"\b(slower|less movement|less motion|lower speed)\b"),
 ("speed", "up", "abs", r"\b(fast|rapid|rapidly|quick|quickly|vigorous|significant movement|large movement|substantial movement|high speed|active movement)\b"),
 ("speed", "down", "abs", r"\b(slow|still|stationary|static|motionless|minimal movement|minimal motion|little movement|little motion|low speed|steady|near[- ]zero speed)\b"),
 ("forward", "down", "cmp", r"\b(less forward|further back|farther back|more retracted)\b"), ("forward", "up", "cmp", r"\b(further forward|farther forward|more forward)\b"),
 ("forward", "down", "abs", r"\b(upright|minimal forward( lean(ing)?)?|little forward lean(ing)?|no forward lean(ing)?)\b"),
 ("forward", "zero", "zero", r"\b(minimal lean(ing)?|little lean(ing)?|no lean(ing)?|lean(ing)? is minimal)\b"),
 ("sideways", "zero", "zero", r"\b(minimal sideways|no sideways|little sideways)\b"),
 ("sideways", "up", "abs", r"\bleans? (sideways )?(to the |toward(s)? the )?right\b"), ("sideways", "down", "abs", r"\bleans? (sideways )?(to the |toward(s)? the )?left\b"),
 ("forward", "up", "chg", r"\b(moves forward|moves further forward|shifts forward|moving forward)\b"), ("forward", "down", "chg", r"\b(moves back|pulls back|retracts|moving back)\b"),
 ("forward", "up", "abs", r"\b(forward|extended|outstretched)\b"), ("forward", "down", "abs", r"\b(retracted|pulled back|close to the body|backward|leans? back)\b"),
 ("turn", "up", "abs", r"\bturn(s|ed|ing)?( sharply| slightly| strongly)?( to the| toward(s)? the| towards)? right\b"),
 ("turn", "down", "abs", r"\bturn(s|ed|ing)?( sharply| slightly| strongly)?( to the| toward(s)? the| towards)? left\b"),
 ("turn", "zero", "zero", r"\b(facing forward|straight ahead|minimal head (turn|turning|rotation)|no head turn)\b"),
 ("height", "up", "cmp", r"\b(higher|more elevated|more raised)\b"), ("height", "down", "cmp", r"\b(lower|less elevated)\b"),
 ("height", "up", "chg", r"\b(rises|rose|raises|lifts|goes up|moves up)\b"), ("height", "down", "chg", r"\b(drops|dropped|lowers|falls|goes down|moves down)\b"),
 ("height", "up", "abs", r"\b(raised|elevated|lifted|high|upward|above the neck)\b"),
 ("height", "down", "abs", r"\b(lowered|low|downward|below the neck|hanging|resting|rests|looking down|tilted down|bowed)\b"),
]
PRED = {("height", "arm"): "{s}_wrist_height", ("height", "head"): "head_height", ("forward", "arm"): "{s}_wrist_forward", ("forward", "torso"): "lean_forward",
        ("to_head", "arm"): "{s}_wrist_to_head", ("to_head", "head"): "{s}_wrist_to_head", ("speed", "arm"): "{s}_hand_speed", ("turn", "head"): "head_turn",
        ("sideways", "torso"): "lean_sideways", ("sideways", "head"): "head_turn", ("zero_forward", "torso"): "lean_forward"}

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[_'\"()]", " ", t.lower().replace("’", "'"))).strip()

def class_regex(name):
    return r"\b" + r"\s+(?:a\s+|an\s+|the\s+)?".join(map(re.escape, name.split())) + r"\b"

def subject_before(t, pos, fallback):
    best = (-1, fallback)
    for subj, rx in SUBJECTS:
        for m in re.finditer(rx, t[:pos]):
            if m.start() > best[0]: best = (m.start(), subj)
    return best[1], best[0]

def side_near(t, pos, fallback):
    m = list(re.finditer(r"\b(right|left)\b", t[max(0, pos - 40):pos + 1]))
    return m[-1].group(1) if m else fallback

def parse(text, claim_group, cls_tokens):
    """-> list of (predicate, direction, kind, baseline_token or None, window or None, span text)."""
    t = norm(text)
    for tok, rx in cls_tokens: t = re.sub(rx, f" {tok} ", t)
    t = re.sub(r"\s+", " ", t); m_cut = CUT.search(t); t = t[:m_cut.start()] if m_cut else t; t = NAMING.sub(lambda m: " " * len(m.group(0)), t); out = []; gside = claim_group.split("_")[0] if claim_group.endswith("_arm") else None
    gsubj = {"right_arm": "arm", "left_arm": "arm", "head": "head", "torso": "torso"}.get(claim_group, "arm")
    wins = [w for w, rx in WINDOW_WORDS if re.search(rx, t)]; win = wins[0] if len(wins) == 1 else None
    def emit(fam, subj, side, d, kind, m):
        if NEG.search(t[max(0, m.start() - 25):m.start()]): return
        key = ("zero_forward", subj) if (fam == "forward" and d == "zero" and subj == "torso") else (fam, subj)
        p = PRED.get(key) or PRED.get((fam, subj))
        if p is None: return
        if "{s}" in p:
            if side is None: return
            p = p.format(s=side)
        base = None
        if kind == "cmp":
            mt = re.match(r"[^.;]{0,60}?\bthan\b([^,;.]*)", t[m.end():])
            if not mt: return  # implicit comparatives are not judged
            ph = mt.group(1)
            if re.search(r"runner[- ]up|other class|alternative", ph): base = "@runner"
            elif re.search(r"predicted|this class|the prediction", ph): base = "@pred"
            else:
                c = re.search(r"\bcls\d+\b", ph); base = c.group(0) if c else "?" + ph.strip()
        elif kind == "abs" and (mr := re.match(r"[^.;,]{0,40}?\b(relative to|compared (to|with))\b([^,;.]*)", t[m.end():])):
            ph = mr.group(3); kind = "cmp"
            if re.search(r"runner[- ]up|other class|alternative", ph): base = "@runner"
            elif re.search(r"predicted|this class|the prediction", ph): base = "@pred"
            else:
                c = re.search(r"\bcls\d+\b", ph); base = c.group(0) if c else "?" + ph.strip()
        elif DESCRIBES_CLASS.search(t[m.end():]) or re.search(r"\btypical(ly)?\b[^,;]{0,15}$", t[max(0, m.start() - 20):m.start()]):
            return  # the words describe a class, not this clip's movement
        out.append((p, d, kind, base, win, m.group(0)))
    # 1. explicitly named measurements with generic level words in the same clause
    for fam, subj, rx in NAMED:
        for m in re.finditer(rx, t):
            clause = t[m.end():].split(";")[0].split(",")[0][:80]; side = (m.group(1) or "").strip() or gside if subj == "arm" else None
            pre = t[max(0, m.start() - 20):m.start()]; hit = None
            for d, kind, prx in PRE_LEVEL:
                if re.search(prx, pre):
                    if d == "down" and fam in ("forward", "sideways", "turn") and "minimal" in pre: d, kind = "zero", "zero"
                    if fam in ("turn", "sideways") and kind == "abs": continue
                    class M0: pass
                    mm = M0(); mm.start = lambda s=m.start(): s; mm.end = lambda e=m.end(): e; mm.group = lambda *_: pre.strip() + " " + m.group(0)
                    emit(fam, subj, side, d, kind, mm); hit = True; break
            if hit:
                t = t[:max(0, m.start() - 20)] + " " * (m.end() - max(0, m.start() - 20)) + t[m.end():]; continue
            for d, kind, grx in GENERIC:
                g = re.search(grx, clause)
                if g:
                    if fam in ("turn", "sideways") and kind == "abs": continue
                    if d == "zero" and fam in ("speed", "height", "to_head"): d, kind = "down", "abs"
                    if d == "zero" and fam not in ("forward", "sideways", "turn"): continue
                    if kind == "chg" and fam in ("turn", "sideways"): continue
                    class M: pass
                    mm = M(); mm.start = lambda s=m.end() + g.start(): s; mm.end = lambda e=m.end() + g.end(): e; mm.group = lambda *_: m.group(0) + " " + g.group(0)
                    emit(fam, subj, side, d, kind, mm); end = m.end() + g.end(); break
            else:
                end = m.end()
            t = t[:m.start()] + " " * (end - m.start()) + t[end:]
    # 2. descriptive patterns
    for fam, d, kind, rx in PATTERNS:
        for m in list(re.finditer(rx, t)):
            subj, spos = subject_before(t, m.start(), gsubj)
            if fam == "to_head": subj = "arm"
            if fam == "turn" or (fam == "height" and subj == "head"): subj = "head" if fam == "turn" or subj == "head" else subj
            if fam == "sideways": subj = "head" if subj == "head" else "torso"
            if fam == "forward" and d == "zero": subj = "torso" if subj != "arm" else subj
            side = side_near(t, spos if spos >= 0 else m.start(), gside) if subj == "arm" else None
            emit(fam, subj, side, d, kind, m)
        t = re.sub(rx, lambda m: " " * len(m.group(0)), t)
    return out

def value(ev_pred, w):
    v = ev_pred["value_by_window"]
    if w is None:
        xs = [v[k] for k in dna.WINDOWS if v[k] is not None]; return float(np.mean(xs)) if xs else np.nan
    return np.nan if v[w] is None else float(v[w])

def typical(ev_pred, which, w):
    d = ev_pred[which]; return float(np.mean([d[k] for k in dna.WINDOWS])) if w is None else float(d[w])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); a = ap.parse_args()
    out = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_dna_movement_check"; out.mkdir(parents=True, exist_ok=False)
    d = dna.load(); y = d.meta.y.to_numpy(); cls_tokens = sorted([(f"cls{i}", class_regex(dna.pretty(c))) for i, c in enumerate(d.classes)], key=lambda z: -len(z[1]))
    tok2name = {f"cls{i}": dna.pretty(c) for i, c in enumerate(d.classes)}; pop = {}
    for s in (0, 1, 2):
        tr = np.flatnonzero(d.meta[f"split{s}"] == "train"); pv = dna.predicates(d.x[tr], d.fidx); pop[s] = {}
        for k, v in pv.items():
            win = v[np.isfinite(v)]
            with np.errstate(all="ignore"): wh = np.nanmean(v, 1); wh = wh[np.isfinite(wh)]
            pop[s][k] = {"window": np.percentile(win, [25, 50, 75]), "whole": np.percentile(wh, [25, 50, 75]),
                         "abs_window": np.percentile(np.abs(win), [50, 75]), "abs_whole": np.percentile(np.abs(wh), [50, 75]),
                         "iqr": float(np.subtract(*np.percentile(win, [75, 25])))}
    S_rows, C_rows = [], []
    for l in (ROOT / "configs/llm_evidence_dna.txt").read_text().splitlines():
        if l.startswith("#") or not l.strip(): continue
        evf = ROOT / l.split()[0]; dd = evf.parent / "llm"; kind_set = "probes" if "probe_evidence" in l else "real"
        evs = {}
        for e in map(json.loads, evf.read_text().splitlines()): evs[str(e.get("probe_id", e["sample_index"]))] = e
        clf = "mlp" if "_mlp" in str(evf) else "logreg"
        for tag in a.tags:
            f = dd / f"{tag}.jsonl"
            if not f.exists(): continue
            ver = sorted(glob.glob(str(dd / f"{tag}_verified_[0-9]*")))[-1]; V = pd.read_csv(ver + "/claims.csv")
            tier = {(str(k), int(n)): (t, kd) for k, n, t, kd in zip(V.key, V.claim_no, V.tier, V.kind)}
            for rec in map(json.loads, f.read_text().splitlines()):
                ev = evs[rec["key"]]; s = ev["split"]; P = {p["id"]: p for p in ev["predicates"]}; Pn = {p["name"]: p for p in ev["predicates"]}
                pn, rn = ev["prediction"]["name"], ev["runner_up"]["name"]
                nums_ok = set()
                for p in ev["predicates"]:
                    for kk in ("value_by_window", "typical_for_predicted_class", "typical_for_runner_up_class"):
                        vals = [v for v in p[kk].values() if v is not None]; nums_ok |= set(vals); nums_ok |= {float(np.mean(vals))} if vals else set()
                for g in ev["groups"]:
                    nums_ok |= {g["contribution_to_prediction_vs_runner_up"], g["contribution_from_missing_detections"], g["detected_fraction"], *g["contribution_by_window"].values()}
                nums_ok |= {ev["prediction"]["probability"], ev["runner_up"]["probability"]}
                for j, c in enumerate((rec["parsed"] or {}).get("claims", [])):
                    text = c.get("text", ""); grp = c["group"]; cw = c.get("window", "whole_clip"); cw = None if cw in ("whole_clip", None) else cw
                    if "claim_type" in c: toward = pn if c["claim_type"] == "supports_prediction" else rn if c["claim_type"] == "supports_runner_up" else None
                    else: toward = c.get("toward_class")
                    other = rn if toward == pn else pn if toward == rn else None
                    t_tier, t_kind = tier.get((str(rec["key"]), j), ("", ""))
                    base_row = {"set": kind_set, "split": s, "clf": clf, "tag": tag, "key": rec["key"], "participant": ev["participant"], "claim_no": j, "group": grp,
                                "claim_window": cw or "whole_clip", "toward": toward, "model_tier": t_tier, "model_kind": t_kind, "text": text}
                    # A. cited measurements
                    a_ver = []
                    for pid in c.get("evidence_ids", []) or []:
                        if pid not in P or other is None: continue
                        p = P[pid]; v = value(p, cw); tw = typical(p, "typical_for_predicted_class" if toward == pn else "typical_for_runner_up_class", cw)
                        to = typical(p, "typical_for_runner_up_class" if toward == pn else "typical_for_predicted_class", cw); tol = max(0.01, 0.05 * pop[s][p["name"]]["iqr"])
                        if not np.isfinite(v): verdict = "no_value"
                        else: dlt = abs(v - to) - abs(v - tw); verdict = "supported" if dlt > tol + 1e-9 else "contradicted" if dlt < -tol - 1e-9 else "borderline"
                        a_ver.append(verdict); S_rows.append({**base_row, "check": "A_cited", "predicate": p["name"], "direction": f"toward {toward}", "kind": "nearer_typical",
                                                             "baseline": other, "window": cw or "whole_clip", "value": v, "reference": tw, "reference2": to, "verdict": verdict, "span": pid})
                    # B. text statements
                    b_ver = []
                    for (pname, dr, kd, btok, win, span) in parse(text, grp, cls_tokens):
                        if pname not in Pn: continue
                        p = Pn[pname]; w = win or cw; v = value(p, w); ps = pop[s][pname]; ref, ref2, base = np.nan, np.nan, ""
                        if not np.isfinite(v): verdict = "no_value"
                        elif kd == "cmp":
                            if btok == "@runner": bname = rn
                            elif btok == "@pred": bname = pn
                            elif btok and btok.startswith("?"):
                                cand = [nm for nm in (pn, rn) if re.search(r"\b" + re.escape(nm.split()[0]) + r"\b", btok)]; bname = cand[0] if len(cand) == 1 else None
                            else: bname = tok2name.get(btok)
                            if bname not in (pn, rn): verdict = "baseline_unknown"
                            else:
                                base = bname; ref = typical(p, "typical_for_predicted_class" if bname == pn else "typical_for_runner_up_class", w); tol = max(0.01, 0.05 * ps["iqr"])
                                diff = (v - ref) * (1 if dr == "up" else -1); verdict = "supported" if diff > tol + 1e-9 else "contradicted" if diff < -tol - 1e-9 else "borderline"
                        elif kd == "chg":
                            if w not in ("middle", "end"): verdict = "not_judged"
                            else:
                                prev = {"middle": "start", "end": "middle"}[w]; ref = value(p, prev); tol = max(0.01, 0.05 * ps["iqr"]); base = f"previous third ({prev})"
                                diff = (v - ref) * (1 if dr == "up" else -1); verdict = "no_value" if not np.isfinite(ref) else "supported" if diff > tol + 1e-9 else "contradicted" if diff < -tol - 1e-9 else "borderline"
                        elif kd == "zero":
                            q = ps["abs_window"] if w else ps["abs_whole"]; ref, ref2 = q; base = "population |value| median / Q3"
                            verdict = "supported" if abs(v) <= q[0] else "contradicted" if abs(v) >= q[1] else "borderline"
                        else:
                            q = ps["window"] if w else ps["whole"]; base = "population quartiles"
                            if dr == "up": ref, ref2 = q[1], q[0]; verdict = "supported" if v >= q[1] else "contradicted" if v <= q[0] else "borderline"
                            else: ref, ref2 = q[1], q[2]; verdict = "supported" if v <= q[1] else "contradicted" if v >= q[2] else "borderline"
                        b_ver.append(verdict); S_rows.append({**base_row, "check": "B_text", "predicate": pname, "direction": dr, "kind": kd, "baseline": base,
                                                             "window": w or "whole_clip", "value": v, "reference": ref, "reference2": ref2, "verdict": verdict, "span": span})
                    # C. numbers
                    nums = re.findall(r"(?<![A-Za-z\d.])[-+]?\d*\.\d+", text); bad = []
                    for n in nums:
                        dp = len(n.split(".")[1]); x = float(n)
                        if not any(round(v, dp) == round(x, dp) or round(abs(v), dp) == round(abs(x), dp) for v in nums_ok): bad.append(n)
                    judged = [z for z in b_ver if z in ("supported", "contradicted", "borderline")]
                    C_rows.append({**base_row, "A_n": len(a_ver), "A_contradicted": a_ver.count("contradicted"), "A_supported": a_ver.count("supported"),
                                   "B_n": len(judged), "B_contradicted": judged.count("contradicted"), "B_supported": judged.count("supported"),
                                   "C_numbers": len(nums), "C_numbers_not_in_evidence": len(bad), "C_bad": " ".join(bad)})
    S = pd.DataFrame(S_rows); C = pd.DataFrame(C_rows); S.to_csv(out / "statements.csv", index=False); C.to_csv(out / "claims.csv", index=False)
    print(out); print(len(S), len(C))

if __name__ == "__main__":
    main()
