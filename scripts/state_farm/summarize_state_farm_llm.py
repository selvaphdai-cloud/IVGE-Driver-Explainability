#!/usr/bin/env python3
"""Pooled State Farm explanation results (paper Tables 12 and 13): for each tag, the newest <tag>_verified_* folder next to every
evidence file listed in the --sets config files (written by verify_llm_claims.py through score_llm_runs.sh). Items of the
template (or any tag) can be restricted to the items explained by the first tag (--restrict), as in the paper.
Metrics: format failures; items fully correct (parsed, no narration error); claims with any error; correctly narrated support
claims that fail the model check (evidence >= 0.2 in the claimed direction but tier contradicted or negligible), per classifier;
on flipped probes, first claim / any claim names the edited part, and precision of support claims without filter and among key
claims (item means), and the claim-level precision of support claims whose group passes the 90% conformal threshold of its
fold (scores and thresholds from logs/current_conformal.txt; skipped if that pointer is missing). CIs: 2,000 bootstrap resamples
of drivers (--ci-unit item resamples items instead).
Writes <out>/summary.csv, items.csv, claims.csv. Usage:
  summarize_state_farm_llm.py --sets configs/llm_evidence_v3.txt configs/llm_evidence_v3_folds1to4.txt \
      --tags qwen3.6_latest_p3 gemma4_12b_p3 template_top3 --restrict qwen3.6_latest_p3 --out results/<dir>"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from ivge.paths import PATHS, pointer

def label(tag):
    for suf in ("_p3", "_p4", "_top3"):
        if tag.endswith(suf): tag = tag[: -len(suf)]
    return tag

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", type=Path, required=True); ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--restrict", default=None); ap.add_argument("--ci-unit", choices=["driver", "item"], default="driver"); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    subj = pd.read_csv(PATHS.state_farm_features / "metadata.csv", dtype=str, keep_default_na=False).subject_id.to_numpy()
    Is, Cs = [], []
    for cfg in a.sets:
        for line in (ROOT / cfg if not cfg.is_absolute() else cfg).read_text().splitlines():
            if not line.strip() or line.startswith("#"): continue
            ev_path = ROOT / line.split()[0]; models = line.split()[1]; d = ev_path.parent / "llm"
            evs = [json.loads(l) for l in ev_path.read_text().splitlines() if l.strip()]
            key = lambda e: str(e.get("probe_id", e["sample_index"]))
            meta = {key(e): {"fold": e["fold"], "driver": subj[int(e["sample_index"])]} for e in evs}
            kind_set = "probes" if "probe_id" in evs[0] else "real"; clf = "MLP" if "mlp" in models else "logistic"
            keep = None
            for t in a.tags:
                hits = sorted(glob.glob(str(d / f"{t}_verified_*")))
                if not hits: print("missing", d, t); continue
                q = hits[-1]; I = pd.read_csv(q + "/items.csv"); C = pd.read_csv(q + "/claims.csv")
                for X in (I, C):
                    X["key"] = X.key.astype(str); X["tag"] = label(t); X["kind_set"] = kind_set; X["clf"] = clf; X["source"] = str(Path(q).relative_to(ROOT))
                    X["fold"] = X.key.map(lambda k: meta[k]["fold"]); X["driver"] = X.key.map(lambda k: meta[k]["driver"])
                if a.restrict and t == a.restrict: keep = set(I.key)
                if a.restrict and t != a.restrict and keep is not None:
                    I = I[I.key.isin(keep)]; C = C[C.key.isin(keep)]
                Is.append(I); Cs.append(C)
    I = pd.concat(Is, ignore_index=True); C = pd.concat(Cs, ignore_index=True); C["error_type"] = C.error_type.fillna("")
    C["err"] = (C.error_type != "").astype(float); I["fully_ok"] = (I.parse_ok & (I.n_errors == 0)).astype(float); rng = np.random.default_rng(0)
    def cb(g, col):
        g = g[g[col].notna()]
        if not len(g): return ""
        unit = g["driver"] if a.ci_unit == "driver" else g.index
        t = g.groupby(unit)[col].agg(["sum", "count"]); s, n = t["sum"].to_numpy(float), t["count"].to_numpy(float); k = len(t)
        idx = rng.integers(0, k, (2000, k)); e = s[idx].sum(1) / n[idx].sum(1); lo, hi = np.percentile(e, [2.5, 97.5]); return f"{g[col].mean():.3f} ({lo:.3f}-{hi:.3f})"
    conf = None
    try:
        cd = pointer("current_conformal"); Sc = pd.read_csv(cd / "scores_all.csv"); Sc["s"] = Sc.interv.where(Sc.detected, -np.inf).fillna(-np.inf)
        Pp = pd.read_csv(cd / "per_probe_sets.csv"); thr = Pp[(Pp.score == "interv") & (Pp.alpha == 0.1)].groupby(["clf", "fold"]).threshold.first().to_dict()
        cc = C[(C.kind_set == "probes") & (C.kind == "support") & (C.sign == 1)].copy(); cc["clfk"] = cc.clf.map({"logistic": "logreg", "MLP": "mlp"}); cc["probe_id"] = cc.key.astype(int)
        conf = cc.merge(Sc[["clf", "fold", "probe_id", "group", "s", "is_cause"]].rename(columns={"clf": "clfk"}), on=["clfk", "fold", "probe_id", "group"], how="left")
        conf["keep"] = [s_ >= thr[(k_, f_)] for s_, k_, f_ in zip(conf.s, conf.clfk, conf.fold)]
    except (FileNotFoundError, KeyError) as exc:
        print("conformal filter skipped:", exc)
    rows = []
    for t in dict.fromkeys(label(x) for x in a.tags):
        i, c = I[I.tag == t], C[C.tag == t]
        if not len(i): continue
        cs = c[(c.kind == "support") & (c.narration == "consistent")].copy(); cs["dis"] = cs.evidence_intervention_disagree.astype(float)
        ip = i[i.kind_set == "probes"].copy()
        for col in ("unverified_first_claim_is_cause", "unverified_names_cause"):
            ip[col] = ip[col].map(lambda v: 1.0 if v is True or v == "True" or v == 1 else 0.0)
        rows.append({"model": t, "items": len(i), "drivers": i.driver.nunique(), "format_failure": f"{1 - i.parse_ok.mean():.3f}", "items_fully_correct": cb(i, "fully_ok"),
                     "claims_with_error": cb(c, "err"), "mlp_correct_claims_failing_intervention": cb(cs[cs.clf == "MLP"], "dis"),
                     "logistic_same": f"{cs[cs.clf == 'logistic'].dis.mean():.3f}", "probe_first_claim_is_cause": cb(ip, "unverified_first_claim_is_cause"),
                     "probe_names_cause_any": cb(ip, "unverified_names_cause"), "probe_cause_precision": cb(ip, "unverified_cause_precision"),
                     "probe_key_claim_precision": cb(ip, "verified_cause_precision"), "median_latency": i.latency_s.median(), "mean_latency": i.latency_s.mean(),
                     "probe_precision_conformal90": (f"{conf[(conf.tag == t) & conf.keep].is_cause.mean():.3f}" if conf is not None else "")})
    R = pd.DataFrame(rows); R.to_csv(a.out / "summary.csv", index=False); I.to_csv(a.out / "items.csv", index=False); C.to_csv(a.out / "claims.csv", index=False)
    (a.out / "README.md").write_text(f"State Farm LLM results; sets {[str(s) for s in a.sets]}, tags {a.tags}, restrict {a.restrict}, CI unit {a.ci_unit}.\n")
    pd.set_option("display.width", 250); print(R.T.to_string())

if __name__ == "__main__":
    main()
