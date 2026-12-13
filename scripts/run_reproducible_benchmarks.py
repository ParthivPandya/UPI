"""Standalone reproducible benchmark & ablation script recording environment versions, dataset hashes, and manifests."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn

from upi import Modality, PatternEngine, ReplicationEvidence, __version__
from upi.benchmarks import run_all_benchmarks


def run_ablation_study(seed: int = 42) -> dict[str, Any]:
    """Compare (1) Baseline, (2) Unvalidated Noise Augmentation, (3) UPI-Validated Motif Transfer via walk-forward CV."""
    rng = np.random.default_rng(seed)
    eng = PatternEngine(":memory:")
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5

    s_train = rng.normal(0.0, 0.15, size=180)
    for pos in (20, 65, 110, 150):
        s_train[pos : pos + 16] += motif
    ds_train = eng.ingest(s_train, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ablate-src", source_id="plant_a")
    cands = eng.discover(ds_train, algorithms=["temporal"], window_size=16)
    pat = next(c for c in cands if c.pattern.pattern_type == "time_series_motif").pattern
    eng.register(pat)

    # Plant B independent validation
    s_rep = rng.normal(0.0, 0.15, size=180)
    for pos in (16, 48, 96, 144):
        s_rep[pos : pos + 16] += motif
    ds_rep = eng.ingest(s_rep, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ablate-rep", source_id="plant_b")
    eng.evaluate(
        pat,
        dataset=ds_rep,
        replication=ReplicationEvidence(
            dataset_id=ds_rep.dataset_id,
            dataset_hash=ds_rep.dataset_hash,
            source_id="plant_b",
            cohort_id="bench_2",
            independence_method="verified_cohort",
            is_independent_replication=True,
        ),
        seed=seed,
    )

    # Plant C evaluation windows (motif vs energy-matched distractor at arbitrary offsets)
    distractor = np.cos(np.linspace(0, 5 * np.pi, 16)) * 2.5
    X_rows, y_rows = [], []
    for i in range(140):
        w = rng.normal(0.0, 0.4, size=48)
        off = int(rng.integers(0, 32))
        if i % 2 == 0:
            w[off : off + 16] += motif * 1.5
            y_rows.append(1)
        else:
            w[off : off + 16] += distractor * 1.5
            y_rows.append(0)
        X_rows.append(w)
    X = np.asarray(X_rows)
    y = np.asarray(y_rows)

    rep_upi = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y,
        target_domain="ablate_plant_c",
        task_type="classification",
        cv_strategy="walk_forward",
        seed=seed,
    )

    def _noise_feature(X_in: np.ndarray, _p: Any) -> np.ndarray:
        return np.random.default_rng(seed + 7).normal(0.0, 5.0, size=(len(X_in), 20))

    rep_noise = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y,
        target_domain="ablate_plant_c_noise",
        task_type="classification",
        cv_strategy="walk_forward",
        pattern_feature_fn=_noise_feature,
        seed=seed,
    )

    return {
        "source_dataset_hash": ds_train.dataset_hash,
        "replication_dataset_hash": ds_rep.dataset_hash,
        "baseline_walk_forward_acc": rep_upi.baseline_mean,
        "unvalidated_noise_ablation": {
            "assisted_acc": rep_noise.pattern_assisted_mean,
            "delta": rep_noise.performance_delta,
            "verdict": rep_noise.verdict,
        },
        "upi_validated_motif_ablation": {
            "assisted_acc": rep_upi.pattern_assisted_mean,
            "delta": rep_upi.performance_delta,
            "ci_95": [rep_upi.delta_ci_lower, rep_upi.delta_ci_upper],
            "p_value": rep_upi.p_value,
            "verdict": rep_upi.verdict,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full reproducible UPI benchmark & ablation package.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/manifest.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.exists() else {}
    report = {
        "environment": {
            "upi_version": __version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "manifest": manifest,
        "benchmarks": run_all_benchmarks(seed=args.seed),
        "ablations": run_ablation_study(seed=args.seed),
    }
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote reproducible benchmark artifact to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
