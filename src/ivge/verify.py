"""Claim verifier: a claim about a body-part group is tested by moving that group to a reference pose
(training drivers only) and re-running the frozen classifier; the effect must beat B random feature sets
of the same size drawn from the other detected features."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np

@dataclass
class ClaimResult:
    group: str
    target: int
    contrast: int
    reference: str
    status: str            # verified | rejected | undetected | no_null (cannot be calibrated)
    effect: float          # drop in log p(target) - log p(contrast); positive = group supports target over contrast
    null_percentile: float
    null_median: float
    n_cols_moved: int
    null_displacement_ratio: float = float("nan")  # median displacement of null sets / displacement of the claim
    tier: str = ""         # contradicted | negligible | supported | key | undetected

class Verifier:
    def __init__(self, model, x_train, y_train, groups: dict, n_null: int = 50, delta_min: float = 0.2,
                 min_detected_fraction: float = 0.5, seed: int = 0, detection_cols: dict | None = None):
        self.model, self.groups, self.n_null, self.delta_min, self.min_det = model, {k: np.asarray(v) for k, v in groups.items()}, n_null, delta_min, min_detected_fraction
        self.rng = np.random.default_rng(seed); self.seed = int(seed)
        self.det_cols = {k: np.asarray(v) for k, v in (detection_cols or groups).items()}
        sd = np.nanstd(x_train, 0); self.sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        self.null_mode = "displacement_matched"; self.n_candidates = 8 * n_null; self.null_quantile = 0.95
        pop = np.nanmedian(x_train, 0); self.ref = {"population": np.where(np.isfinite(pop), pop, 0.0)}
        for c in np.unique(y_train):  # any number of classes (State Farm 10, Drive&Act 35)
            cm = np.nanmedian(x_train[y_train == c], 0); self.ref[f"class_{int(c)}"] = np.where(np.isfinite(cm), cm, self.ref["population"])

    @staticmethod
    def _margin(p, a, b):
        return np.log(np.clip(p[:, a], 1e-12, None)) - np.log(np.clip(p[:, b], 1e-12, None))

    def test(self, xi: np.ndarray, group: str, target: int, contrast: int, reference: str = "population", sign: int = 1) -> ClaimResult:
        cols = self.groups[group]; det = cols[np.isfinite(xi[cols])]
        dc = self.det_cols[group]
        if np.isfinite(xi[dc]).mean() < self.min_det:
            return ClaimResult(group, target, contrast, reference, "undetected", float("nan"), float("nan"), float("nan"), int(len(det)), tier="undetected")
        others = np.setdiff1d(np.flatnonzero(np.isfinite(xi)), cols); k = min(len(det), len(others))
        if k < max(3, len(det) // 2):
            b2 = np.repeat(xi[None, :], 2, axis=0); b2[1, det] = self.ref[reference][det]
            m2 = self._margin(self.model.proba(b2), target, contrast); eff = float(sign * (m2[0] - m2[1]))
            return ClaimResult(group, target, contrast, reference, "no_null", eff, float("nan"), float("nan"), int(len(det)), tier=self._tier(eff, False))
        ref = self.ref[reference]
        disp = np.abs(xi - ref) / self.sd; d_claim = float(disp[det].sum())
        # Null sets are seeded from (seed, input, group, reference) so a decision does not depend on call order.
        import zlib
        rng = np.random.default_rng([self.seed, zlib.crc32(np.nan_to_num(xi).astype(np.float32).tobytes()), zlib.crc32(f"{group}|{reference}".encode())])
        cand = np.stack([rng.choice(others, size=k, replace=False) for _ in range(self.n_candidates)])
        d_cand = disp[cand].sum(1)
        if self.null_mode == "displacement_matched" and d_claim > 0:
            keep = np.argsort(np.abs(np.log((d_cand + 1e-9) / d_claim)))[: self.n_null]
        else:
            keep = np.arange(self.n_null)
        picks = cand[keep]; ratio = float(np.median(d_cand[keep]) / d_claim) if d_claim > 0 else float("nan")
        batch = np.repeat(xi[None, :], 2 + self.n_null, axis=0)
        batch[1, det] = ref[det]
        for b, pick in enumerate(picks):
            batch[2 + b, pick] = ref[pick]
        m = self._margin(self.model.proba(batch), target, contrast)
        effect = sign * (m[0] - m[1]); null = sign * (m[0] - m[2:])
        pct = float((null < effect).mean())
        if self.null_mode == "displacement_matched" and not (0.5 <= ratio <= 2.0):
            return ClaimResult(group, target, contrast, reference, "no_null", float(effect), pct, float(np.median(null)), int(len(det)), ratio, tier=self._tier(effect, False))
        ok = effect >= self.delta_min and pct >= self.null_quantile
        return ClaimResult(group, target, contrast, reference, "verified" if ok else "rejected", float(effect), pct, float(np.median(null)), int(len(det)), ratio, tier=self._tier(effect, ok))

    def test_absence(self, xi: np.ndarray, group: str, target: int, contrast: int, reference: str = "population", sign: int = 1) -> ClaimResult:
        """Claim 'the group's missing detections push toward target': fill the group's missing values with the reference,
        as if the part had been detected in a typical pose. Effect only, no null, so the best tier is 'supported'.
        This equals the evidence's contribution_from_missing_detections, so it checks the narration, not the attribution."""
        cols = self.groups[group]; miss = cols[~np.isfinite(xi[cols])]
        if len(miss) == 0:
            return ClaimResult(group, target, contrast, reference, "nothing_missing", float("nan"), float("nan"), float("nan"), 0, tier="invalid")
        b = np.repeat(xi[None, :], 2, axis=0); b[1, miss] = self.ref[reference][miss]
        m = self._margin(self.model.proba(b), target, contrast); eff = float(sign * (m[0] - m[1]))
        return ClaimResult(group, target, contrast, reference, "effect_only", eff, float("nan"), float("nan"), int(len(miss)), tier=self._tier(eff, False))

    def _tier(self, effect: float, key: bool) -> str:
        if effect <= -self.delta_min: return "contradicted"
        if effect < self.delta_min: return "negligible"
        return "key" if key else "supported"
