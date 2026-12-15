"""Empirical P1 benchmark modules: Leakage TPR/FPR calibration, 10k-1M streaming scale, and mixed/FE comparisons."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from veripattern.analyze import analyze
from veripattern.ingestion.engine import UniversalIngestionEngine
from veripattern.leakage.auditor import LeakageAuditor


def run_leakage_auditor_benchmark(seed: int = 42) -> dict[str, Any]:
    """
    Evaluate LeakageAuditor sensitivity (TPR), false-positive rate (FPR), FNR,
    precision, recall, category coverage, runtime, and peak traced memory across
    both positive leakage traps and difficult clean controls (high-dim, imbalanced, missing values).
    """
    rng = np.random.default_rng(seed)
    auditor = LeakageAuditor()

    n = 120
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    y_bal = (x0 + 0.5 * x1 > 0.0).astype(int)
    base_df = pd.DataFrame({"s0": x0, "s1": x1, "s2": rng.normal(0.0, 1.0, n), "s3": rng.normal(0.0, 1.0, n)})
    ts_ok = pd.date_range("2026-01-01", periods=n, freq="5min")
    groups_tr = np.array([f"tr_g{i // 4}" for i in range(n)])
    groups_te = np.array([f"te_g{i // 4}" for i in range(30)])
    test_clean = pd.DataFrame(
        {
            "s0": rng.normal(0.0, 1.0, 30),
            "s1": rng.normal(0.0, 1.0, 30),
            "s2": rng.normal(0.0, 1.0, 30),
            "s3": rng.normal(0.0, 1.0, 30),
        }
    )

    scenarios: list[tuple[str, str, bool, dict[str, Any]]] = []

    # 1. Target copy proxy (TRUE LEAK)
    df_tgt = base_df.copy()
    df_tgt["leaked_label_copy"] = y_bal.astype(float)
    scenarios.append(("target_proxy", "target_leakage", True, {"X": df_tgt, "y": y_bal, "X_test": test_clean.assign(leaked_label_copy=0.0), "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 2. Future column (TRUE LEAK)
    df_fut = base_df.copy()
    df_fut["future_failure_lead1"] = rng.normal(size=n)
    scenarios.append(("future_column", "future_leakage", True, {"X": df_fut, "y": y_bal, "X_test": test_clean.assign(future_failure_lead1=0.0), "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 3. Unsorted timestamps (TRUE LEAK)
    ts_bad = ts_ok.to_list()
    ts_bad[10], ts_bad[50] = ts_bad[50], ts_bad[10]
    scenarios.append(("unsorted_timestamps", "future_leakage", True, {"X": base_df, "y": y_bal, "X_test": test_clean, "timestamps": ts_bad, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 4. Train/test exact overlap (TRUE LEAK)
    scenarios.append(("row_overlap", "train_test_overlap", True, {"X": base_df, "y": y_bal, "X_test": pd.concat([test_clean.iloc[:20], base_df.iloc[:10]], ignore_index=True), "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 5. Entity group overlap (TRUE LEAK)
    scenarios.append(("group_overlap", "group_overlap", True, {"X": base_df, "y": y_bal, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": np.array(["tr_g0"] * 30), "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 6. Duplicate rows (TRUE LEAK)
    df_dup = pd.concat([base_df.iloc[:30]] * 4, ignore_index=True)
    scenarios.append(("duplicate_inflation", "duplicate_rows", True, {"X": df_dup, "y": y_bal, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 7. Nested pre-fitted sklearn Pipeline (TRUE LEAK)
    pipe_fitted = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=2))]).fit(base_df.to_numpy())
    scenarios.append(("nested_prefitted_pipeline", "global_preprocessing_leakage", True, {"X": base_df, "y": y_bal, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [pipe_fitted], "feature_selectors": [], "forecast_horizon": 1}))

    # 8. Pre-fitted selector (TRUE LEAK)
    sel_fitted = SelectKBest(f_classif, k=2).fit(base_df.to_numpy(), y_bal)
    scenarios.append(("prefitted_selector", "feature_selection_leakage", True, {"X": base_df, "y": y_bal, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [sel_fitted], "forecast_horizon": 1}))

    # 9. Cross-split oversampled clones (TRUE LEAK)
    scenarios.append(("smote_clone_leak", "oversampling_leakage", True, {"X": base_df, "y": y_bal, "X_test": base_df.iloc[:15] + 1e-10, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 10. Overlapping rolling window with KFold (TRUE LEAK)
    series_sig = rng.normal(0.0, 1.0, n + 4)
    roll_mat = np.vstack([series_sig[i : i + 4] for i in range(n)])
    scenarios.append(("rolling_window_kfold", "rolling_window_leakage", True, {"X": roll_mat, "y": y_bal, "X_test": test_clean.to_numpy(), "cv_strategy": "kfold", "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # Clean Negative Controls (MUST NOT trigger false critical fail)
    # 11. Clean well-formed temporal split (CLEAN)
    scenarios.append(("clean_complete_evidence", "clean_control", False, {"X": base_df, "y": y_bal, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [StandardScaler()], "feature_selectors": [], "forecast_horizon": 1}))

    # 12. Clean strong legitimate predictor r=0.90 (CLEAN)
    y_reg = 3.0 * x0 + rng.normal(0.0, 1.3, n)
    scenarios.append(("clean_strong_predictor", "clean_control", False, {"X": base_df, "y": y_reg, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 13. Clean 95:5 imbalanced classification (CLEAN)
    y_imb = np.zeros(n, dtype=int)
    y_imb[:6] = 1
    scenarios.append(("clean_imbalanced_95_5", "clean_control", False, {"X": base_df, "y": y_imb, "X_test": test_clean, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    # 14. Clean with NaN missing values + high-dimensional noise columns (CLEAN)
    df_hi = pd.DataFrame(rng.normal(0.0, 1.0, size=(n, 30)), columns=[f"feat_{i}" for i in range(30)])
    df_hi.iloc[::5, 0] = np.nan
    df_hi_te = pd.DataFrame(rng.normal(0.0, 1.0, size=(30, 30)), columns=[f"feat_{i}" for i in range(30)])
    scenarios.append(("clean_high_dim_missing", "clean_control", False, {"X": df_hi, "y": y_bal, "X_test": df_hi_te, "timestamps": ts_ok, "groups": groups_tr, "groups_test": groups_te, "preprocessors": [], "feature_selectors": [], "forecast_horizon": 1}))

    tracemalloc.start()
    t0 = time.perf_counter()
    tp = fp = fn = tn = 0
    per_case: list[dict[str, Any]] = []
    for name, cat, expected_leak, kwargs in scenarios:
        rep = auditor.audit(**kwargs)
        detected = rep.has_failures
        if expected_leak and detected:
            tp += 1
        elif expected_leak and not detected:
            fn += 1
        elif not expected_leak and detected:
            fp += 1
        else:
            tn += 1
        per_case.append(
            {
                "scenario": name,
                "category": cat,
                "expected_leak": expected_leak,
                "detected_failure": detected,
                "overall_assessment": rep.overall_assessment,
                "coverage_pct": rep.evidence_coverage_pct,
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    return {
        "suite": "leakage_auditor_benchmark",
        "scenarios_total": len(scenarios),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "precision": round(precision, 4),
        "recall": round(tpr, 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        "cases": per_case,
    }


def run_streaming_and_scale_benchmark(
    row_tiers: tuple[int, ...] = (10_000, 100_000),
    *,
    chunk_size: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure genuine streaming chunked ingestion & 256-bit HMAC fingerprinting speed/memory across 10k-1M+ tiers."""
    rng = np.random.default_rng(seed)
    ing = UniversalIngestionEngine(fingerprint_key=b"benchmark-key-material-32bytes!!")
    tier_results: list[dict[str, Any]] = []

    for total_rows in row_tiers:
        tracemalloc.start()
        t0 = time.perf_counter()
        chunk_count = 0
        for idx, off in enumerate(range(0, total_rows, chunk_size)):
            chunk_df = pd.DataFrame(
                {
                    "s0": rng.normal(0.0, 1.0, min(chunk_size, total_rows - off)),
                    "s1": rng.normal(0.0, 1.0, min(chunk_size, total_rows - off)),
                }
            )
            _ = ing.ingest(chunk_df, modality="tabular", domain="scale_stream", dataset_id=f"stream-chunk-{idx}")
            chunk_count += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rps = total_rows / max(1e-6, elapsed_ms / 1000.0)
        tier_results.append(
            {
                "rows": total_rows,
                "chunks": chunk_count,
                "elapsed_ms": round(elapsed_ms, 2),
                "rows_per_sec": round(rps, 1),
                "peak_memory_kb": round(peak_bytes / 1024.0, 2),
            }
        )

    return {
        "suite": "streaming_and_row_scale",
        "chunk_size": chunk_size,
        "tiers": tier_results,
    }


def run_feature_engineering_and_mixed_benchmark(seed: int = 42) -> dict[str, Any]:
    """Compare VeriPattern mixed categorical nested CV & temporal workflow vs manual FE + check optional tools."""
    rng = np.random.default_rng(seed)
    n_tr, n_te = 120, 40
    cats = rng.choice(["pump_a", "pump_b", "pump_c"], size=n_tr)
    num = rng.normal(0.0, 1.0, size=n_tr)
    y_tr = ((num > 0.0) | (cats == "pump_a")).astype(int)
    df_tr = pd.DataFrame({"pressure": num, "machine_type": cats, "y": y_tr})
    df_te = pd.DataFrame(
        {
            "pressure": rng.normal(0.0, 1.0, size=n_te),
            "machine_type": rng.choice(["pump_a", "pump_b", "pump_unseen"], size=n_te),
            "y": rng.integers(0, 2, size=n_te),
        }
    )
    mixed_rep = analyze(
        df_tr,
        target="y",
        task="classification",
        test_data=df_te,
        non_temporal=True,
        independent_entities=True,
        categorical_strategy="auto",
        n_splits=4,
        seed=seed,
    )

    # Compare manual lag/rolling FE vs plain LR on synthetic tabularized windows
    sig = rng.normal(0.0, 1.0, 180)
    roll_df = pd.DataFrame({"x": sig, "roll_mean_3": pd.Series(sig).rolling(3, min_periods=1).mean(), "roll_std_3": pd.Series(sig).rolling(3, min_periods=1).std().fillna(0.0)})
    y_ts = (pd.Series(sig).rolling(3, min_periods=1).mean() > 0.1).astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=4, shuffle=False)
    raw_accs: list[float] = []
    fe_accs: list[float] = []
    for tr, te in cv.split(roll_df, y_ts):
        sc1 = StandardScaler().fit(roll_df[["x"]].iloc[tr])
        m1 = LogisticRegression(max_iter=300, random_state=seed).fit(sc1.transform(roll_df[["x"]].iloc[tr]), y_ts[tr])
        raw_accs.append(float((m1.predict(sc1.transform(roll_df[["x"]].iloc[te])) == y_ts[te]).mean()))
        sc2 = StandardScaler().fit(roll_df.iloc[tr])
        m2 = LogisticRegression(max_iter=300, random_state=seed).fit(sc2.transform(roll_df.iloc[tr]), y_ts[tr])
        fe_accs.append(float((m2.predict(sc2.transform(roll_df.iloc[te])) == y_ts[te]).mean()))

    optional_ecosystem: dict[str, bool] = {}
    for mod in ("tsfresh", "openml", "flaml", "autogluon"):
        try:
            __import__(mod)
            optional_ecosystem[mod] = True
        except ImportError:
            optional_ecosystem[mod] = False

    return {
        "suite": "mixed_categorical_and_fe_comparison",
        "mixed_categorical_columns": mixed_rep.categorical_columns,
        "mixed_holdout_evaluated": mixed_rep.test_report is not None,
        "mixed_holdout_baseline": mixed_rep.test_report.baseline_score if mixed_rep.test_report else None,
        "mixed_holdout_assisted": mixed_rep.test_report.pattern_assisted_score if mixed_rep.test_report else None,
        "manual_fe_raw_acc": round(float(np.mean(raw_accs)), 4),
        "manual_fe_rolling_acc": round(float(np.mean(fe_accs)), 4),
        "optional_benchmarks_installed": optional_ecosystem,
    }
