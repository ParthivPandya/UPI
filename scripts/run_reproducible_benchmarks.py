"""Standalone reproducible multi-dataset benchmark & ablation runner (real public datasets + real AST repo audit + synthetic ablations)."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from veripattern import Modality, PatternEngine, ReplicationEvidence, __version__, audit_leakage
from veripattern.adapters import (
    LightGBMPatternAdapter,
    PyTorchTabularClassifier,
    VeriPatternPatternFeatureTransformer,
    XGBoostPatternAdapter,
)
from veripattern.benchmarks import (
    run_all_benchmarks,
    run_external_leakage_benchmark,
    run_feature_engineering_and_mixed_benchmark,
    run_leakage_auditor_benchmark,
    run_leakage_challenge_suite,
    run_streaming_and_scale_benchmark,
)


def _per_sample_deterministic_noise(X_in: np.ndarray, _p: Any, *, seed: int = 42, dims: int = 20) -> np.ndarray:
    """Generate unique deterministic noise per row hash so train & test rows never receive identical RNG indices."""
    out = np.empty((len(X_in), dims), dtype=float)
    for idx, row in enumerate(X_in):
        digest = hashlib.sha256(f"{seed}:".encode() + np.asarray(row, dtype=float).tobytes()).digest()
        row_seed = int.from_bytes(digest[:8], "little")
        out[idx] = np.random.default_rng(row_seed).normal(0.0, 5.0, size=dims)
    return out


def run_ablation_study(seed: int = 42) -> dict[str, Any]:
    """Compare Baseline, Unvalidated Per-Sample Noise Augmentation, and UPI-Validated Motif Transfer via walk-forward CV."""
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
        strict_task_type=True,
        cv_strategy="walk_forward",
        seed=seed,
    )

    rep_noise = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y,
        target_domain="ablate_plant_c_noise",
        task_type="classification",
        strict_task_type=True,
        cv_strategy="walk_forward",
        pattern_feature_fn=lambda arr, p: _per_sample_deterministic_noise(arr, p, seed=seed),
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


def run_real_world_multidataset_suite(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    """Per-dataset and per-seed evaluation on real bundled UCI datasets + real UPI Python AST source repository."""
    wine = load_wine()
    wine_per_seed: list[dict[str, Any]] = []
    for sd in seeds:
        t0 = time.perf_counter()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        lr_base, lr_upi, rf_base, rf_upi, f1_base, f1_upi = [], [], [], [], [], []
        for tr_i, te_i in skf.split(wine.data, wine.target):
            X_tr, X_te = wine.data[tr_i], wine.data[te_i]
            y_tr, y_te = wine.target[tr_i], wine.target[te_i]
            eng_f = PatternEngine(":memory:")
            c_f = eng_f.discover(
                eng_f.ingest(pd.DataFrame(X_tr, columns=wine.feature_names), modality=Modality.TABULAR, domain="wine"),
                algorithms=["statistical"],
                seed=sd,
            )
            regs = [c.pattern for c in c_f if c.pattern.pattern_type == "multivariate_regime"]
            trf = VeriPatternPatternFeatureTransformer(regs).fit(X_tr)
            X_tr_u, X_te_u = trf.transform(X_tr), trf.transform(X_te)

            sc = StandardScaler()
            pb_lr = LogisticRegression(max_iter=500, random_state=sd).fit(sc.fit_transform(X_tr), y_tr).predict(sc.transform(X_te))
            pa_lr = LogisticRegression(max_iter=500, random_state=sd).fit(sc.fit_transform(X_tr_u), y_tr).predict(sc.transform(X_te_u))
            lr_base.append(accuracy_score(y_te, pb_lr))
            lr_upi.append(accuracy_score(y_te, pa_lr))
            f1_base.append(f1_score(y_te, pb_lr, average="macro"))
            f1_upi.append(f1_score(y_te, pa_lr, average="macro"))

            pb_rf = RandomForestClassifier(n_estimators=40, random_state=sd).fit(X_tr, y_tr).predict(X_te)
            pa_rf = RandomForestClassifier(n_estimators=40, random_state=sd).fit(X_tr_u, y_tr).predict(X_te_u)
            rf_base.append(accuracy_score(y_te, pb_rf))
            rf_upi.append(accuracy_score(y_te, pa_rf))
        wine_per_seed.append(
            {
                "seed": sd,
                "lr_baseline_acc": round(float(np.mean(lr_base)), 4),
                "lr_upi_acc": round(float(np.mean(lr_upi)), 4),
                "lr_baseline_f1": round(float(np.mean(f1_base)), 4),
                "lr_upi_f1": round(float(np.mean(f1_upi)), 4),
                "rf_baseline_acc": round(float(np.mean(rf_base)), 4),
                "rf_upi_acc": round(float(np.mean(rf_upi)), 4),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    # Real clinical Breast Cancer cohort transfer with consumer RandomForest + Brier/ROC-AUC
    bc = load_breast_cancer()
    df_bc = pd.DataFrame(bc.data, columns=[str(c) for c in bc.feature_names])
    eng_bc = PatternEngine(":memory:")
    ds_a = eng_bc.ingest(df_bc.iloc[0::2].reset_index(drop=True), modality=Modality.TABULAR, domain="oncology", dataset_id="bc-even")
    bc_cands = eng_bc.discover(ds_a, algorithms=["statistical"], corr_threshold=0.7)
    top_bc = next(c for c in bc_cands if c.pattern.pattern_type == "bivariate_association")
    eng_bc.register(top_bc)
    df_b = df_bc.iloc[1::2].reset_index(drop=True)
    rep_bc = eng_bc.evaluate_transfer(
        top_bc.pattern.pattern_id,
        df_b.to_numpy(dtype=float),
        bc.target[1::2],
        target_domain="oncology",
        task_type="classification",
        strict_task_type=True,
        eval_metric="brier",
        estimator=RandomForestClassifier(n_estimators=40, random_state=seeds[0]),
        seed=seeds[0],
    )

    # Multiclass PR-AUC + Brier on real UCI Digits subset (5 classes, fast CI runtime)
    digits = load_digits(n_class=5)
    eng_dig = PatternEngine(":memory:")
    ds_dig = eng_dig.ingest(digits.data[:400], modality=Modality.TABULAR, domain="digits", dataset_id="dig-sub")
    dig_cand = next(c for c in eng_dig.discover(ds_dig, algorithms=["statistical"], n_clusters=5) if c.pattern.pattern_type == "multivariate_regime")
    eng_dig.register(dig_cand)
    rep_dig = eng_dig.evaluate_transfer(
        dig_cand.pattern.pattern_id,
        digits.data[400:],
        digits.target[400:],
        target_domain="digits",
        task_type="classification",
        strict_task_type=True,
        eval_metric="pr_auc",
        estimator=RandomForestClassifier(n_estimators=30, random_state=seeds[0]),
        seed=seeds[0],
    )

    # 3-repo genuine external codebase AST reuse: stdlib asyncio -> stdlib email -> src/upi/
    import asyncio
    import email

    asyncio_dir = Path(asyncio.__file__).resolve().parent
    email_dir = Path(email.__file__).resolve().parent
    src_root = Path(__file__).resolve().parent.parent / "src" / "veripattern"

    def _read_py(root_dir: Path, limit: int, *, recursive: bool = False) -> dict[str, str]:
        paths = sorted(root_dir.rglob("*.py") if recursive else root_dir.glob("*.py"))[:limit]
        return {str(p.relative_to(root_dir)): p.read_text(encoding="utf-8", errors="ignore") for p in paths}

    src_asyncio = _read_py(asyncio_dir, 12)
    src_email = _read_py(email_dir, 12)
    py_sources = _read_py(src_root, 15, recursive=True)

    eng_ext = PatternEngine(":memory:")
    ds_a = eng_ext.ingest(src_asyncio, modality=Modality.CODE, domain="python_software_engineering", dataset_id="stdlib-asyncio", source_id="cpython_asyncio")
    ext_cands = eng_ext.discover(ds_a, algorithms=["software_ast"])
    ext_pat = next((c for c in ext_cands if c.pattern.pattern_type == "ast_nested_loop"), ext_cands[0])
    eng_ext.register(ext_pat)

    ds_b = eng_ext.ingest(src_email, modality=Modality.CODE, domain="python_software_engineering", dataset_id="stdlib-email", source_id="cpython_email")
    eval_ext = eng_ext.evaluate(
        ext_pat,
        dataset=ds_b,
        replication=ReplicationEvidence(
            dataset_id=ds_b.dataset_id,
            dataset_hash=ds_b.dataset_hash,
            source_id="cpython_email",
            cohort_id="cpython_email_repo",
            independence_method="external_audit",
            is_independent_replication=True,
        ),
        seed=seeds[0],
    )
    ds_upi_target = eng_ext.ingest(py_sources, modality=Modality.CODE, domain="python_software_engineering", dataset_id="veripattern-src-repo", source_id="upi_repo")
    ext_occs = eng_ext.find_occurrences(ext_pat.pattern.pattern_id, ds_upi_target, persist=True)

    # Real UCI Diabetes regression batch-FDR transfer (multi-candidate BH correction + holdout)
    diab = load_diabetes()
    eng_diab = PatternEngine(":memory:")
    ds_d_tr = eng_diab.ingest(
        pd.DataFrame(diab.data[:220], columns=[str(c) for c in diab.feature_names]),
        modality=Modality.TABULAR,
        domain="clinical_diabetes",
        dataset_id="diab-tr",
    )
    diab_cands = [
        c for c in eng_diab.discover(ds_d_tr, algorithms=["statistical"], corr_threshold=0.35, n_clusters=3, seed=seeds[0])
        if c.pattern.pattern_type in ("bivariate_association", "multivariate_regime")
    ]
    for c in diab_cands:
        eng_diab.register(c)
    diab_batch_rep = eng_diab.evaluate_transfer_batch(
        [c.pattern.pattern_id for c in diab_cands],
        diab.data[220:],
        diab.target[220:],
        target_domain="clinical_diabetes",
        task_type="regression",
        strict_task_type=True,
        eval_metric="rmse",
        correction_method="benjamini_hochberg",
        holdout_fraction=0.25,
        estimator=Ridge(alpha=1.0),
        seed=seeds[0],
    )
    # Standard polynomial engineered baseline comparison on same diabetes holdout split
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xd_tr, Xd_te = poly.fit_transform(diab.data[:330]), poly.transform(diab.data[330:])
    yd_tr, yd_te = diab.target[:330], diab.target[330:]
    poly_preds = Ridge(alpha=1.0).fit(StandardScaler().fit_transform(Xd_tr), yd_tr).predict(StandardScaler().fit(Xd_tr).transform(Xd_te))
    poly_rmse = round(float(np.sqrt(np.mean((yd_te - poly_preds) ** 2))), 4)

    _ = brier_score_loss  # imported sanity check for packaging
    return {
        "uci_wine_per_seed": wine_per_seed,
        "uci_breast_cancer_partitioned_reuse_brier": {
            "evidence_level": "partitioned_project_reuse",
            "estimator": rep_bc.estimator_used,
            "metric": rep_bc.metric_name,
            "baseline_brier": rep_bc.baseline_mean,
            "assisted_brier": rep_bc.pattern_assisted_mean,
            "verdict": rep_bc.verdict,
        },
        "uci_digits_multiclass_pr_auc": {
            "estimator": rep_dig.estimator_used,
            "metric": rep_dig.metric_name,
            "baseline_pr_auc": rep_dig.baseline_mean,
            "assisted_pr_auc": rep_dig.pattern_assisted_mean,
            "verdict": rep_dig.verdict,
        },
        "uci_diabetes_batch_fdr_transfer": {
            "evidence_level": "dataset_replication",
            "hypothesis_count": diab_batch_rep.hypothesis_count,
            "accepted_count": len(diab_batch_rep.accepted_pattern_ids),
            "rejected_count": len(diab_batch_rep.rejected_pattern_ids),
            "poly_engineered_rmse": poly_rmse,
        },
        "external_multi_repo_ast_reuse": {
            "evidence_level": "external_replication",
            "source_repo": "cpython_stdlib_asyncio",
            "validation_repo": "cpython_stdlib_email",
            "target_repo": "veripattern_src",
            "replication_status": eval_ext.replication_status,
            "target_occurrences_found": len(ext_occs),
            "target_files_scanned": len(py_sources),
        },
    }


def run_competitive_ml_baselines(seed: int = 42) -> dict[str, Any]:
    """
    Head-to-head reproducible comparison against real baselines:
      - LogisticRegression, RandomForestClassifier, XGBoost, LightGBM, PyTorch MLP,
        and VeriPattern-assisted LogReg (with memory/runtime & leakage audit rate).
    """
    import time as _time
    import tracemalloc

    wine = load_wine()
    X, y = wine.data, wine.target
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    models_spec: dict[str, Any] = {
        "logistic_regression": lambda sd: LogisticRegression(max_iter=500, random_state=sd),
        "random_forest": lambda sd: RandomForestClassifier(n_estimators=40, random_state=sd),
        "pytorch_mlp": lambda sd: PyTorchTabularClassifier(epochs=25, random_state=sd),
    }
    if XGBoostPatternAdapter.is_available():
        models_spec["xgboost"] = lambda sd: XGBoostPatternAdapter.default_estimator(is_clf=True, random_state=sd)
    if LightGBMPatternAdapter.is_available():
        models_spec["lightgbm"] = lambda sd: LightGBMPatternAdapter.default_estimator(is_clf=True, random_state=sd)

    comparison: dict[str, dict[str, Any]] = {}
    for name, fn in models_spec.items():
        tracemalloc.start()
        t0 = _time.perf_counter()
        accs, f1s = [], []
        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X[tr])
            X_te_s = sc.transform(X[te])
            est = fn(seed + fold_idx)
            est.fit(X_tr_s, y[tr])
            preds = est.predict(X_te_s)
            accs.append(accuracy_score(y[te], preds))
            f1s.append(f1_score(y[te], preds, average="macro"))
        elapsed = (_time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        comparison[name] = {
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "elapsed_ms": round(elapsed, 2),
            "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        }

    tracemalloc.start()
    t_vp = _time.perf_counter()
    vp_accs, vp_f1s = [], []
    for tr, te in skf.split(X, y):
        eng_f = PatternEngine(":memory:")
        ds_f = eng_f.ingest(pd.DataFrame(X[tr], columns=wine.feature_names), modality=Modality.TABULAR, domain="wine")
        regs = [
            c.pattern
            for c in eng_f.discover(ds_f, algorithms=["statistical"], seed=seed)
            if c.pattern.pattern_type == "multivariate_regime"
        ]
        trf = VeriPatternPatternFeatureTransformer(regs).fit(X[tr])
        Xtr_u, Xte_u = trf.transform(X[tr]), trf.transform(X[te])
        sc = StandardScaler()
        preds = (
            LogisticRegression(max_iter=500, random_state=seed)
            .fit(sc.fit_transform(Xtr_u), y[tr])
            .predict(sc.transform(Xte_u))
        )
        vp_accs.append(accuracy_score(y[te], preds))
        vp_f1s.append(f1_score(y[te], preds, average="macro"))
    vp_elapsed = (_time.perf_counter() - t_vp) * 1000.0
    _, vp_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    comparison["veripattern_logreg_assisted"] = {
        "mean_accuracy": round(float(np.mean(vp_accs)), 4),
        "mean_macro_f1": round(float(np.mean(vp_f1s)), 4),
        "elapsed_ms": round(vp_elapsed, 2),
        "peak_memory_kb": round(vp_peak / 1024.0, 2),
    }

    rng = np.random.default_rng(seed)
    X_base = pd.DataFrame(rng.normal(size=(50, 3)), columns=["f0", "f1", "f2"])
    X_clean_te = pd.DataFrame(rng.normal(size=(20, 3)), columns=["f0", "f1", "f2"])
    y_base = (0.8 * X_base["f0"] + 0.7 * X_base["f1"] > 0).astype(int)
    trap_results = {
        "target_proxy_caught": audit_leakage(X_base.assign(leaked_target=y_base.astype(float)), y_base).has_failures,
        "future_col_caught": audit_leakage(X_base.assign(future_signal_lead1=rng.normal(size=50)), y_base).has_failures,
        "row_overlap_caught": audit_leakage(X_base, y_base, X_test=X_base.iloc[:5]).has_failures,
        "group_overlap_caught": audit_leakage(X_base, y_base, groups=[i // 2 for i in range(50)], groups_test=[0, 1, 99]).has_failures,
        "prefit_scaler_caught": audit_leakage(X_base, y_base, preprocessors=[StandardScaler().fit(X_base.to_numpy())]).has_failures,
        "clean_dataset_passes": audit_leakage(
            X_base,
            y_base,
            X_test=X_clean_te,
            groups=[i // 2 for i in range(50)],
            groups_test=[100 + i // 2 for i in range(20)],
            preprocessors=[],
            feature_selectors=[],
            non_temporal=True,
        ).passed,
    }
    return {"wine_models": comparison, "leakage_traps": trap_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full reproducible VeriPattern benchmark & ablation package.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-1m", action="store_true", help="Include 1,000,000-row streaming scale benchmark tier")
    parser.add_argument("--openml", action="store_true", help="Also run optional OpenML dataset checks when network is available")
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/manifest.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.exists() else {}
    tiers = (10_000, 100_000, 1_000_000) if args.include_1m else (10_000, 100_000)
    report = {
        "environment": {
            "veripattern_version": __version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "manifest": manifest,
        "benchmarks": run_all_benchmarks(seed=args.seed),
        "real_world_multidataset": run_real_world_multidataset_suite(seeds=(args.seed, args.seed + 1, args.seed + 2)),
        "competitive_baselines": run_competitive_ml_baselines(seed=args.seed),
        "ablations": run_ablation_study(seed=args.seed),
        "leakage_calibration": run_leakage_auditor_benchmark(seed=args.seed),
        "leakage_challenge_210": run_leakage_challenge_suite(scenarios_per_category=15, seed=args.seed),
        "external_leakage_benchmark": run_external_leakage_benchmark(seed=args.seed, try_openml=args.openml),
        "streaming_scale": run_streaming_and_scale_benchmark(row_tiers=tiers, seed=args.seed),
        "mixed_categorical_and_fe": run_feature_engineering_and_mixed_benchmark(seed=args.seed),
    }
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote reproducible benchmark artifact to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
