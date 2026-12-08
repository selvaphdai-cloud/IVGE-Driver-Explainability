#!/usr/bin/env python3
"""Pooled Custom Collected Dataset explanation results (10 sets: 5 State Farm folds x 2 classifiers; 12 real driver frames + 12 flipped probes each).
For each tag (llm/<tag>.jsonl in every set) the stage-2 verifier is run once per set (verify_<tag>/, skipped if present). Metrics follow
the paper's LLM tables. Conformal filter on probe claims: the claimed group's model-check score must reach (a) the State Farm 90%
threshold of that fold, or (b) the Custom Collected Dataset threshold recalibrated on the other videos' probes. CIs: 2,000 bootstrap resamples of Custom Collected Dataset
source frames. Usage: summarize_custom_llm.py --items DIR --sets DIR --tags template qwen3.6_v4 gemma4_12b_v4 --out DIR"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivge import custom as amrita  # the Custom Collected Dataset (recorded at Amrita)
from ivge.paths import pointer
from recognition_transfer import MODELS
V = ROOT / "scripts/state_farm/verify_llm_claims.py"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", type=Path, required=True); ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    Cs, Is = [], []
    for d in sorted(a.items.glob("*_fold?")):
        kind, fold = d.name.split("_fold"); fold = int(fold)
        meta = {str(e["probe_id"]): e for e in map(json.loads, (d / "evidence.jsonl").read_text().splitlines())}
        for t in a.tags:
            src = d / "llm" / f"{t}.jsonl"; vd = d / f"verify_{t}"
            if not src.exists(): print("missing", src); continue
            if not (vd / "claims.csv").exists():
                r = subprocess.run([sys.executable, str(V), "--evidence", str(d / "evidence.jsonl"), "--llm", str(src), "--models", str(MODELS[kind]), "--probes", str(d), "--out", str(vd)], capture_output=True, text=True)
                assert r.returncode == 0, r.stderr[-2000:]
            C = pd.read_csv(vd / "claims.csv"); I = pd.read_csv(vd / "items.csv")
            for X in (C, I):
                X["tag"] = t; X["clf"] = kind; X["fold"] = fold; X["key"] = X.key.astype(str)
                X["amrita_index"] = X.key.map(lambda k: meta[k]["amrita_index"]); X["video"] = X.key.map(lambda k: meta[k]["video"])
                X["is_probe"] = X.key.map(lambda k: "probe_truth" in meta[k]); X["source_probe_id"] = X.key.map(lambda k: meta[k].get("probe_truth", {}).get("source_probe_id", -1))
            Cs.append(C); Is.append(I)
    C = pd.concat(Cs, ignore_index=True); I = pd.concat(Is, ignore_index=True); C["error_type"] = C.error_type.fillna(""); C["err"] = (C.error_type != "").astype(float)
    I["fully_ok"] = (I.parse_ok & (I.n_errors == 0)).astype(float); rng = np.random.default_rng(0)
    def cb(g, col):
        g = g[g[col].notna()]
        if not len(g): return ""
        t = g.groupby("amrita_index")[col].agg(["sum", "count"]); s, n = t["sum"].to_numpy(float), t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (2000, k)); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    # conformal thresholds: State Farm (per clf, fold) and Custom Collected Dataset leave-one-video-out (per clf, held-out video)
    sets = pd.read_csv(a.sets / "per_probe_sets.csv"); SC = pd.read_csv(a.sets / "scores_all.csv"); SC["s"] = SC.interv.where(SC.detected, -np.inf).fillna(-np.inf)
    t_sf = sets[(sets.method == "state_farm_threshold") & (sets.alpha == 0.1)].groupby(["clf", "fold"]).threshold.first().to_dict()
    t_am = sets[(sets.method == "amrita_recalibrated") & (sets.alpha == 0.1)].groupby(["clf", "held_out_video"]).threshold.first().to_dict()
    P = C[C.is_probe & (C.kind == "support") & (C.sign == 1)].copy()
    P = P.merge(SC[["clf", "fold", "probe_id", "group", "s", "is_cause"]].rename(columns={"probe_id": "source_probe_id"}), on=["clf", "fold", "source_probe_id", "group"], how="left")
    P["conf_sf"] = [s >= t_sf[(c, f)] for s, c, f in zip(P.s, P.clf, P.fold)]; P["conf_am"] = [s >= t_am[(c, v)] for s, c, v in zip(P.s, P.clf, P.video)]
    IP = I[I.is_probe].copy()
    def hits(t, mask=None, first=False):
        g = P[(P.tag == t) & (mask if mask is not None else True)]
        if first: g = g.sort_values("claim_no").groupby(["clf", "fold", "key"]).head(1)
        h = g.groupby(["clf", "fold", "key"]).is_cause.any().rename("hit").reset_index()
        m = IP[IP.tag == t].merge(h, on=["clf", "fold", "key"], how="left"); m["hit"] = m.hit.eq(True).astype(float); return m
    rows = []
    for t in a.tags:
        i, c = I[I.tag == t], C[C.tag == t]; cs = c[(c.kind == "support") & (c.narration == "consistent")].copy(); cs["dis"] = cs.evidence_intervention_disagree.astype(float)
        sup = c[c.kind == "support"].copy(); sup["contra"] = sup.tier.eq("contradicted").astype(float); sup["key_"] = sup.tier.eq("key").astype(float)
        p = P[P.tag == t]
        rows.append({"tag": t, "items": len(i), "format_failure": f"{1 - i.parse_ok.mean():.3f}", "items_fully_correct": cb(i, "fully_ok"), "claims_with_error": cb(c, "err"),
                     "claims_per_item": f"{i.n_claims.mean():.2f}", "support_claims_contradicted": cb(sup, "contra"), "support_claims_key": cb(sup, "key_"),
                     "mlp_correct_claims_failing_model_check": cb(cs[cs.clf == "mlp"], "dis"), "logreg_correct_claims_failing_model_check": cb(cs[cs.clf == "logreg"], "dis"),
                     "probe_first_claim_names_cause": cb(hits(t, first=True), "hit"), "probe_any_claim_names_cause": cb(hits(t), "hit"),
                     "precision_none": f"{p.is_cause.mean():.3f}", "precision_conf90_state_farm_threshold": f"{p[p.conf_sf].is_cause.mean():.3f}",
                     "precision_conf90_amrita_recalibrated": f"{p[p.conf_am].is_cause.mean():.3f}", "probe_support_claims": len(p),
                     "median_latency_s": f"{i.latency_s.median():.1f}"})
    R = pd.DataFrame(rows); R.to_csv(a.out / "summary.csv", index=False); C.to_csv(a.out / "claims.csv", index=False); I.to_csv(a.out / "items.csv", index=False); P.to_csv(a.out / "probe_support_claims.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40); print(R.T.to_string())

if __name__ == "__main__":
    main()
