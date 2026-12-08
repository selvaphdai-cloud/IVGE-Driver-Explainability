#!/usr/bin/env python3
"""Pooled Drive&Act LLM results (3 splits x 2 classifiers): narration errors, model check, probe cause recovery and the conformal
filter (group-level intervention threshold calibrated on validation-participant probes). CIs: bootstrap over test participants.
Usage: summarize_dna_llm.py --tags qwen3.6_latest_pd1 gemma4_12b_pd1 template_top3 --out DIR"""
from __future__ import annotations
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False); Cs, Is = [], []
    for l in (ROOT / "configs/llm_evidence_dna.txt").read_text().splitlines():
        if l.startswith("#") or not l.strip(): continue
        d = ROOT / os.path.dirname(l.split()[0]) / "llm"; kind = "probes" if "probe_evidence" in l else "real"
        for t in a.tags:
            q = sorted(glob.glob(str(d / f"{t}_verified_[0-9]*")))[-1]
            C = pd.read_csv(q + "/claims.csv"); I = pd.read_csv(q + "/items.csv")
            for X in (C, I): X["tag"] = t; X["set"] = kind; X["source"] = q
            C = C.merge(I[["key", "split", "clf", "participant"]], on="key"); Cs.append(C); Is.append(I)
    C = pd.concat(Cs, ignore_index=True); I = pd.concat(Is, ignore_index=True); C["error_type"] = C.error_type.fillna(""); C["err"] = (C.error_type != "").astype(float)
    I["fully_ok"] = ((I.parse_ok) & (I.n_errors == 0)).astype(float); rng = np.random.default_rng(0)
    def cb(g, col):
        g = g[g[col].notna()]; t = g.groupby("participant")[col].agg(["sum", "count"]); s = t["sum"].to_numpy(float); n = t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (2000, k)); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    # conformal thresholds (group level, intervention), per split and classifier, calibrated on validation probes
    S = pd.read_csv(ROOT / (ROOT / "logs/current_dna_cause_sets.txt").read_text().strip() / "scores_all.csv"); G = S[S.level == "group"].copy()
    G["s"] = G.interv.where(G.detected, -np.inf).fillna(-np.inf); thr = {}
    for (sp, clf), g in G.groupby(["split", "clf"]):
        cal = np.sort(g[(g.part == "val") & g.is_cause].groupby("probe_id").s.max().to_numpy()); n = len(cal)
        for alpha in (0.1, 0.2): thr[(sp, clf, alpha)] = cal[max(int(np.floor(alpha * (n + 1))) - 1, 0)]
    P = C[(C.set == "probes") & (C.kind == "support") & (C.sign == 1)].copy(); P["probe_id"] = P.key.astype(int)
    P = P.merge(G[["split", "clf", "probe_id", "group", "s", "is_cause"]], on=["split", "clf", "probe_id", "group"], how="left")
    for alpha in (0.1, 0.2): P[f"conf{int(100 - 100 * alpha)}"] = [s_ >= thr[(sp, c, alpha)] for s_, sp, c in zip(P.s, P.split, P.clf)]
    IP = I[I.set == "probes"].copy(); IP["probe_id"] = IP.key.astype(int)
    def item_hits(mask, first=False):
        g = P[mask] if mask is not None else P
        if first: g = g.sort_values("claim_no").groupby(["tag", "split", "clf", "probe_id"]).head(1)
        h = g.groupby(["tag", "split", "clf", "probe_id"]).is_cause.any().rename("hit").reset_index()
        m = IP.merge(h, on=["tag", "split", "clf", "probe_id"], how="left"); m["hit"] = m.hit.eq(True).astype(float); return m
    rows = []
    for t in a.tags:
        i = I[I.tag == t]; c = C[C.tag == t]; cs = c[(c.kind == "support") & (c.narration == "consistent")].copy(); cs["dis"] = cs.evidence_intervention_disagree.astype(float)
        r = {"tag": t, "items": len(i), "format_failure": f"{1 - i.parse_ok.mean():.3f}", "items_fully_correct": cb(i, "fully_ok"), "claims_with_error": cb(c, "err"),
             "claims_per_item": f"{i.n_claims.mean():.2f}", "window_claim_share": f"{(c.window != 'whole_clip').mean():.3f}",
             "H3_contradicts": f"{c.error_type.str.contains('H3').mean():.4f}", "H5_copy": f"{c.error_type.str.contains('H5').mean():.4f}", "H2_undetected": f"{c.error_type.str.contains('H2_').mean():.4f}",
             "mlp_correct_claims_failing_intervention": cb(cs[cs.clf == "mlp"], "dis"), "logreg_same": f"{cs[cs.clf == 'logreg'].dis.mean():.3f}"}
        for name, m in [("probe_first_claim_group_is_cause", item_hits(None, first=True)), ("probe_names_cause_group", item_hits(None)),
                        ("probe_conformal90_names_cause", item_hits(P.conf90)), ("probe_conformal80_names_cause", item_hits(P.conf80))]:
            r[name] = cb(m[m.tag == t], "hit")
        p = P[P.tag == t]; r["probe_support_claims_per_item"] = f"{len(p) / max(len(IP[IP.tag == t]), 1):.2f}"
        r["probe_precision_all/conf90/conf80"] = f"{p.is_cause.mean():.3f} / {p[p.conf90].is_cause.mean():.3f} / {p[p.conf80].is_cause.mean():.3f}"
        w = IP[(IP.tag == t) & (IP.edit_window != "whole")].copy(); w["hit"] = w.names_cause_cell.astype(float); r["window_edits_names_cause_cell"] = cb(w, "hit") if len(w) else ""
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(a.out / "summary.csv", index=False); C.to_csv(a.out / "claims.csv", index=False); I.to_csv(a.out / "items.csv", index=False)
    (a.out / "README.md").write_text("Drive&Act LLM results pooled over splits 0-2 and both classifiers (1,200 items per tag: 600 real chunks, 600 flipped probes of test participants). CIs: bootstrap over the 9 test participants. Conformal filter: group-level intervention threshold calibrated on validation-participant probes (dna_cause_sets).\n")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); print(R.T.to_string())

if __name__ == "__main__":
    main()
