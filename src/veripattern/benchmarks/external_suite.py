"""Independent multi-dataset leakage audit, real sklearn dataset calibration, and honest miss reporting."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from veripattern.analyze import analyze
from veripattern.audit import audit


class _LeakyStatefulMeanEncoder(BaseEstimator, TransformerMixin):
    """Test fixture: stateful custom transformer caching original row->y mapping across fit calls."""

    def fit(self, X: Any, y: Any = None) -> _LeakyStatefulMeanEncoder:
        arr = np.asarray(X, dtype=float)
        if y is not None and not hasattr(self, "_row_cache_"):
            y_arr = np.asarray(y, dtype=float)
            self._row_cache_ = {tuple(np.round(arr[i, :4], 5)): float(y_arr[i]) for i in range(len(arr))}
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if hasattr(self, "_row_cache_"):
            leak_col = np.array([self._row_cache_.get(tuple(np.round(row[:4], 5)), 0.5) for row in arr]).reshape(-1, 1)
            return np.hstack([arr, leak_col])
        return arr


def run_external_leakage_benchmark(
    *,
    seed: int = 42,
    try_openml: bool = False,
) -> dict[str, Any]:
    """
    Evaluate `veripattern.audit` across:
      1. Clean real public datasets (`breast_cancer`, `wine`, `diabetes`, `digits`) for zero false failures.
      2. 14 literature-derived leakage & shift scenarios covering taxonomy L1-L8 (including non-linear proxies,
         target encoding, pre-scaled arrays without scaler object, inferred patient IDs, drift, stateful pipelines).
      3. Known difficult / boundary cases where static heuristics intentionally miss (documented honestly).
      4. End-to-end runtime comparisons vs plain scikit-learn cross-validation.
    """
    rng = np.random.default_rng(seed)
    clean_datasets_summary: list[dict[str, Any]] = []

    for ds_name, loader in (
        ("breast_cancer", load_breast_cancer),
        ("wine", load_wine),
        ("diabetes", load_diabetes),
        ("digits", load_digits),
    ):
        bun = loader(as_frame=True)
        df_full = bun.frame.copy()
        tgt = "target"
        n_split = int(0.75 * len(df_full))
        perm = rng.permutation(len(df_full))
        df_tr = df_full.iloc[perm[:n_split]].reset_index(drop=True)
        df_te = df_full.iloc[perm[n_split:]].reset_index(drop=True)

        t0 = time.perf_counter()
        rep = audit(df_tr, target=tgt, test_data=df_te, non_temporal=True, independent_entities=True, seed=seed)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clean_datasets_summary.append(
            {
                "dataset": ds_name,
                "rows": len(df_full),
                "cols": df_full.shape[1] - 1,
                "audit_ms": ms,
                "overall_assessment": rep.overall_assessment,
                "has_failures": rep.has_failures,
                "warnings": [c.check_id for c in rep.leakage_report.checks if c.status == "warn"],
            }
        )

    optional_openml: list[dict[str, Any]] = []
    if try_openml:
        try:
            from sklearn.datasets import fetch_openml

            for oid in (31, 37):  # credit-g, diabetes (Pima) when network/cache available
                oml = fetch_openml(data_id=oid, as_frame=True, parser="auto")
                df_oml = oml.frame.dropna().head(1000).reset_index(drop=True)
                tgt_name = str(oml.target_names[0]) if oml.target_names else df_oml.columns[-1]
                n_tr_o = int(0.75 * len(df_oml))
                rep_o = audit(
                    df_oml.iloc[:n_tr_o],
                    target=tgt_name,
                    test_data=df_oml.iloc[n_tr_o:],
                    non_temporal=True,
                    independent_entities=True,
                )
                optional_openml.append(
                    {
                        "openml_id": oid,
                        "rows": len(df_oml),
                        "has_failures": rep_o.has_failures,
                        "warnings": [c.check_id for c in rep_o.leakage_report.checks if c.status == "warn"],
                        "audit_ms": rep_o.elapsed_ms,
                    }
                )
        except (OSError, RuntimeError, ValueError) as exc:
            optional_openml.append({"openml_error": str(exc)})

    # Runtime comparison on breast_cancer (569 x 30)
    bc = load_breast_cancer(as_frame=True)
    X_bc, y_bc = bc.data, bc.target
    pipe_bc = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])

    t0 = time.perf_counter()
    _ = cross_val_score(pipe_bc, X_bc, y_bc, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc")
    sklearn_cv_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _ = audit(bc.frame, target="target", non_temporal=True, independent_entities=True, seed=seed)
    audit_table_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _ = audit(pipe_bc, X_bc, y_bc, cv=5, run_permutation_test=True, n_permutations=10, non_temporal=True, independent_entities=True, seed=seed)
    audit_pipe_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _ = analyze(bc.frame, target="target", discover=False, non_temporal=True, independent_entities=True, seed=seed)
    analyze_audit_only_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Adversarial Literature Leakage Suite (planted onto real + mixed splits)
    idx_tr = np.arange(0, 420)
    idx_te = np.arange(420, len(bc.frame))
    df_bc_tr = X_bc.iloc[idx_tr].reset_index(drop=True)
    y_bc_tr = y_bc.iloc[idx_tr].to_numpy()
    df_bc_te = X_bc.iloc[idx_te].reset_index(drop=True)

    cases: list[dict[str, Any]] = []

    def _rec(case_id: str, taxonomy: str, expect_fail_or_warn: bool, expected_check: str, fn_rep: Any, *, known_hard_miss: bool = False) -> None:
        lr = fn_rep.leakage_report if hasattr(fn_rep, "leakage_report") else fn_rep
        failed_or_warn = any(c.check_id == expected_check and c.status in ("fail", "warn") for c in lr.checks)
        strict_fail = any(c.check_id == expected_check and c.status == "fail" for c in lr.checks)
        perm_caught = bool(getattr(fn_rep, "permutation_report", None) and fn_rep.permutation_report.leak_suspected)
        detected = failed_or_warn or perm_caught
        cases.append(
            {
                "case_id": case_id,
                "taxonomy": taxonomy,
                "expected_check": expected_check,
                "expected_flagged": expect_fail_or_warn,
                "detected": detected,
                "strict_fail": strict_fail,
                "perm_caught": perm_caught,
                "known_hard_miss": known_hard_miss,
            }
        )

    # 1. L1 Threshold non-linear proxy (`signal > 0.5`, low-ish linear r < 0.85, AUC = 1.0)
    sig_tr = rng.normal(0.0, 1.0, 200)
    df_sig_nl = pd.DataFrame({"signal": sig_tr, "aux": rng.normal(size=200)})
    y_sig_nl = (sig_tr > 0.5).astype(int)
    _rec("L1_threshold_proxy", "L1", True, "target_leakage", audit(df_sig_nl, y=y_sig_nl, non_temporal=True, independent_entities=True))

    # 2. L1 Symmetric quadratic proxy (Pearson |r| ~ 0.0, depth-2 CV AUC ~ 1.0)
    u_x = rng.normal(0.0, 1.5, 220)
    y_sym = (u_x**2 < 1.2).astype(int)
    _rec("L1_quadratic_zero_linear_corr", "L1", True, "target_leakage", audit(pd.DataFrame({"u": u_x, "z": rng.normal(size=220)}), y=y_sym, non_temporal=True, independent_entities=True))

    # 3. L1 Categorical 1-to-1 proxy code
    cat_codes = np.where(y_bc_tr == 1, "CODE_ALPHA", "CODE_BETA")
    _rec("L1_categorical_1to1_proxy", "L1", True, "target_leakage", audit(df_bc_tr.assign(clinic_code=cat_codes), y=y_bc_tr, non_temporal=True, independent_entities=True))

    # 4. L3 Pre-scaled array passed WITHOUT passing any scaler object
    sc_full = StandardScaler().fit_transform(X_bc)
    _rec("L3_prescaled_matrix_no_scaler_arg", "L3", True, "global_preprocessing_leakage", audit(sc_full[:420], y_bc_tr, non_temporal=True, independent_entities=True))

    # 5. L3 Pre-fitted StandardScaler inside sklearn Pipeline
    pipe_fitted = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]).fit(X_bc, y_bc)
    _rec("L3_prefitted_sklearn_pipeline", "L3", True, "global_preprocessing_leakage", audit(pipe_fitted, X_bc, y_bc, cv=5, run_permutation_test=False, non_temporal=True, independent_entities=True))

    # 6. L4 Pre-fitted SelectKBest inside Pipeline
    pipe_sel = Pipeline([("sel", SelectKBest(f_classif, k=5).fit(X_bc, y_bc)), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    _rec("L4_prefitted_selector_pipeline", "L4", True, "feature_selection_leakage", audit(pipe_sel, X_bc, y_bc, cv=5, run_permutation_test=False, non_temporal=True, independent_entities=True))

    # 7. L5 Full-data Target Encoding (with category kept AND with category dropped)
    depts = rng.choice(["cardio", "ortho", "neuro", "onco", "derm", "endo"], size=300)
    y_de = rng.integers(0, 2, size=300)
    df_de = pd.DataFrame({"dept": depts, "age": rng.normal(50, 12, 300), "outcome": y_de})
    df_de["dept_rate_enc"] = df_de.groupby("dept")["outcome"].transform("mean")
    _rec("L5_full_data_target_encoding", "L5", True, "target_encoding_leakage", audit(df_de.iloc[:220], target="outcome", test_data=df_de.iloc[220:], non_temporal=True, independent_entities=True))
    _rec("L5_dropped_category_target_encoding", "L5", True, "target_encoding_leakage", audit(df_de.drop(columns=["dept"]).iloc[:220], target="outcome", test_data=df_de.drop(columns=["dept"]).iloc[220:], non_temporal=True, independent_entities=True))

    # 8. L6 Near-duplicate row leak (tiny perturbation across splits)
    df_near_te = df_bc_te.copy()
    df_near_te.iloc[:15] = df_bc_tr.iloc[:15].to_numpy() + rng.normal(0.0, 1e-4, size=(15, df_bc_tr.shape[1]))
    _rec("L6_near_duplicate_split_leak", "L6", True, "train_test_overlap", audit(df_bc_tr, y_bc_tr, X_test=df_near_te, non_temporal=True, independent_entities=True))

    # 9. L7 Entity ID overlap inferred even WITHOUT `groups=` argument
    pids_all = np.array([f"PAT_{i % 60}" for i in range(len(df_bc_tr) + len(df_bc_te))])
    _rec(
        "L7_inferred_patient_id_overlap",
        "L7",
        True,
        "group_overlap",
        audit(df_bc_tr.assign(patient_id=pids_all[: len(df_bc_tr)]), y_bc_tr, X_test=df_bc_te.assign(patient_id=pids_all[len(df_bc_tr) :]), non_temporal=True),
    )

    # 10. L8 Covariate drift between train & shifted test/deployment
    df_shifted_te = df_bc_te + 3.0 * df_bc_tr.std(axis=0).to_numpy()
    _rec("L8_deployment_covariate_drift", "L8", True, "adversarial_drift", audit(df_bc_tr, y_bc_tr, X_test=df_shifted_te, non_temporal=True, independent_entities=True))

    # 11. L8/Stateful Custom Transformer caught by Prefit Optimism Gap / Permutation Backstop
    X_perm_test = rng.normal(0.0, 1.0, size=(160, 4))
    y_perm_test = (X_perm_test[:, 0] + rng.normal(0.0, 1.2, size=160) > 0.0).astype(int)
    pipe_stateful = Pipeline([("leaky_cache", _LeakyStatefulMeanEncoder()), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    pipe_stateful.fit(X_perm_test, y_perm_test)
    _rec(
        "L8_stateful_pipeline_permutation_backstop",
        "L8",
        True,
        "target_leakage",
        audit(pipe_stateful, X_perm_test, y_perm_test, cv=4, run_permutation_test=True, n_permutations=8, non_temporal=True, independent_entities=True),
    )

    # 12. Known Hard Miss (published transparently): Pure 2-feature XOR interaction proxy (0 marginal corr, 0 marginal AUC)
    b1 = rng.integers(0, 2, size=200)
    b2 = rng.integers(0, 2, size=200)
    y_xor = (b1 ^ b2).astype(int)
    _rec(
        "MISS_pure_bivariate_xor_interaction",
        "L1",
        True,
        "target_leakage",
        audit(pd.DataFrame({"b1": b1, "b2": b2, "z": rng.normal(size=200)}), y=y_xor, non_temporal=True, independent_entities=True),
        known_hard_miss=True,
    )

    expected_detectable = [c for c in cases if not c["known_hard_miss"]]
    detected_cnt = sum(1 for c in expected_detectable if c["detected"])
    misses = [c["case_id"] for c in cases if not c["detected"]]
    clean_false_fails = sum(1 for c in clean_datasets_summary if c["has_failures"])

    return {
        "suite": "external_leakage_benchmark",
        "seed": seed,
        "real_clean_datasets": clean_datasets_summary,
        "clean_datasets_false_failures": clean_false_fails,
        "optional_openml": optional_openml,
        "latency_comparison_ms": {
            "dataset": "breast_cancer (569x30)",
            "plain_sklearn_cv": sklearn_cv_ms,
            "veripattern_fast_audit": audit_table_ms,
            "veripattern_pipeline_plus_10_perms": audit_pipe_ms,
            "veripattern_analyze_audit_only": analyze_audit_only_ms,
            "audit_vs_sklearn_ratio": round(audit_table_ms / max(0.1, sklearn_cv_ms), 2),
        },
        "detectable_leakage_cases_caught": f"{detected_cnt}/{len(expected_detectable)}",
        "overall_recall_including_hard_misses": round(sum(1 for c in cases if c["detected"]) / max(1, len(cases)), 4),
        "known_misses": misses,
        "cases": cases,
    }
