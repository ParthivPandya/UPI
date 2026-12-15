"""Active Counterexample & Falsification Engine testing pattern failure regimes, slices, and stress shifts."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from veripattern.core.models import PatternDefinition
from veripattern.detectors.registry import DetectorRegistry


class CounterexampleCase(BaseModel):
    """Concrete failing slice, boundary regime, or shift counterexample where a pattern degrades."""

    slice_name: str
    sample_count: int
    baseline_signal: float
    observed_signal: float
    degradation: float
    reason: str


class FalsificationReport(BaseModel):
    """Summary of boundary probing, regime slices, and discovered counterexamples for a pattern."""

    pattern_id: str
    overall_mean_signal: float
    counterexamples_found: int
    regime_invariant: bool
    counterexamples: list[CounterexampleCase] = Field(default_factory=list)
    slices_tested: list[dict[str, Any]] = Field(default_factory=list)
    summary: str


class FalsificationEngine:
    """Probes where discovered patterns break across subpopulations, time quartiles, missingness, and feature shifts."""

    def __init__(self, detector_registry: DetectorRegistry | None = None) -> None:
        self.detectors = detector_registry or DetectorRegistry()

    def find_counterexamples(
        self,
        pattern: PatternDefinition,
        X: np.ndarray,
        y: np.ndarray | None = None,
        *,
        detector: Any = None,
        groups: np.ndarray | None = None,
        shift_sigma: float = 2.0,
        missing_fraction: float = 0.25,
        seed: int = 42,
    ) -> FalsificationReport:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=float) if y is not None else None
        if len(X_arr) < 8:
            raise ValueError("FalsificationEngine requires at least 8 samples.")

        det = detector or self.detectors.resolve(pattern)
        det.fit(pattern, X_arr, y_arr)
        scores_full = np.asarray(det.transform(pattern, X_arr), dtype=float)
        row_sig = np.mean(scores_full, axis=1) if scores_full.ndim > 1 else scores_full.ravel()

        if y_arr is not None and len(y_arr) == len(row_sig) and np.std(row_sig) > 1e-12 and np.std(y_arr) > 1e-12:
            overall_utility = abs(float(np.corrcoef(row_sig, y_arr)[0, 1]))
            metric_kind = "abs_target_corr"
        else:
            overall_utility = float(np.std(row_sig))
            metric_kind = "signal_dispersion"

        def _slice_utility(mask: np.ndarray) -> float:
            s_sub = row_sig[mask]
            if len(s_sub) < 4:
                return overall_utility
            if y_arr is not None and metric_kind == "abs_target_corr":
                y_sub = y_arr[mask]
                if np.std(s_sub) > 1e-12 and np.std(y_sub) > 1e-12:
                    return abs(float(np.corrcoef(s_sub, y_sub)[0, 1]))
                return 0.0
            return float(np.std(s_sub))

        slices_tested: list[dict[str, Any]] = []
        counterexamples: list[CounterexampleCase] = []

        # 1. Early vs Late chronological halves
        mid = len(X_arr) // 2
        for name, mask in (
            ("early_half", np.arange(len(X_arr)) < mid),
            ("late_half", np.arange(len(X_arr)) >= mid),
        ):
            u = _slice_utility(mask)
            deg = overall_utility - u
            slices_tested.append({"slice": name, "n": int(mask.sum()), "utility": round(u, 4)})
            if deg > max(0.15, 0.35 * overall_utility):
                counterexamples.append(
                    CounterexampleCase(
                        slice_name=name,
                        sample_count=int(mask.sum()),
                        baseline_signal=round(overall_utility, 4),
                        observed_signal=round(u, 4),
                        degradation=round(deg, 4),
                        reason=f"Temporal regime shift: pattern {metric_kind} dropped from {overall_utility:.3f} to {u:.3f}.",
                    )
                )

        # 2. Per-group entity failure probing
        if groups is not None and len(groups) == len(X_arr):
            grp_arr = np.asarray(groups)
            for g in np.unique(grp_arr)[:20]:
                mask = grp_arr == g
                if mask.sum() < 4:
                    continue
                u = _slice_utility(mask)
                deg = overall_utility - u
                slices_tested.append({"slice": f"group:{g}", "n": int(mask.sum()), "utility": round(u, 4)})
                if deg > max(0.15, 0.35 * overall_utility):
                    counterexamples.append(
                        CounterexampleCase(
                            slice_name=f"group:{g}",
                            sample_count=int(mask.sum()),
                            baseline_signal=round(overall_utility, 4),
                            observed_signal=round(u, 4),
                            degradation=round(deg, 4),
                            reason=f"Population slice '{g}' failed to exhibit pattern ({metric_kind}={u:.3f} vs overall={overall_utility:.3f}).",
                        )
                    )

        # 3. Feature distribution shift stress test
        col_std = np.nanstd(X_arr, axis=0)
        X_shift = X_arr + shift_sigma * np.where(col_std > 1e-12, col_std, 1.0)
        s_shift = np.asarray(det.transform(pattern, X_shift), dtype=float)
        sig_shift = np.mean(s_shift, axis=1) if s_shift.ndim > 1 else s_shift.ravel()
        mean_drift = abs(float(np.mean(sig_shift)) - float(np.mean(row_sig)))
        slices_tested.append({"slice": f"shift_+{shift_sigma}sigma", "n": len(X_arr), "signal_shift": round(mean_drift, 4)})

        # 4. Missingness stress test
        rng = np.random.default_rng(seed)
        X_miss = X_arr.copy()
        miss_mask = rng.random(X_miss.shape) < missing_fraction
        X_miss[miss_mask] = 0.0
        s_miss = np.asarray(det.transform(pattern, X_miss), dtype=float)
        sig_miss = np.mean(s_miss, axis=1) if s_miss.ndim > 1 else s_miss.ravel()
        if y_arr is not None and metric_kind == "abs_target_corr" and np.std(sig_miss) > 1e-12 and np.std(y_arr) > 1e-12:
            u_miss = abs(float(np.corrcoef(sig_miss, y_arr)[0, 1]))
            deg_miss = overall_utility - u_miss
            slices_tested.append({"slice": "zero_imputed_missing_stress", "n": len(X_arr), "utility": round(u_miss, 4)})
            if deg_miss > max(0.15, 0.35 * overall_utility):
                counterexamples.append(
                    CounterexampleCase(
                        slice_name="zero_imputed_missing_stress",
                        sample_count=len(X_arr),
                        baseline_signal=round(overall_utility, 4),
                        observed_signal=round(u_miss, 4),
                        degradation=round(deg_miss, 4),
                        reason=f"Missingness fragility ({missing_fraction:.0%} zeroed): pattern strength degraded from {overall_utility:.3f} to {u_miss:.3f}.",
                    )
                )

        summary = (
            f"Falsification probe on '{pattern.pattern_id}': found {len(counterexamples)} counterexample(s) "
            f"across {len(slices_tested)} slices (baseline {metric_kind}={overall_utility:.3f})."
        )
        return FalsificationReport(
            pattern_id=pattern.pattern_id,
            overall_mean_signal=round(overall_utility, 4),
            counterexamples_found=len(counterexamples),
            regime_invariant=len(counterexamples) == 0,
            counterexamples=counterexamples,
            slices_tested=slices_tested,
            summary=summary,
        )
