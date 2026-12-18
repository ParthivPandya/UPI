"""200+ scenario Public Leakage Challenge Suite with per-category sensitivity, specificity, FDR & Wilson CIs."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from veripattern.leakage.auditor import LeakageAuditor


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def run_leakage_challenge_suite(
    *,
    scenarios_per_category: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate LeakageAuditor across 14 scenario families (10 leaky positive families, 4 clean/hard-benign
    negative families; default 15 variants each = 210 independently seeded scenarios).
    Explicitly tracks false negatives (e.g. pure bivariate XOR interactions) and false positives separately
    from covariate distribution shift.
    """
    t0 = time.perf_counter()
    auditor = LeakageAuditor()
    records: list[dict[str, Any]] = []

    categories: list[tuple[str, bool]] = [
        ("simple_target_leakage", True),
        ("nonlinear_target_leakage", True),
        ("xor_higher_order_interactions", True),
        ("future_information_leakage", True),
        ("duplicate_entities", True),
        ("near_duplicate_rows", True),
        ("group_leakage", True),
        ("panel_time_series_leakage", True),
        ("label_window_overlap", True),
        ("target_encoding_and_resampling", True),
        ("clean_iid_tabular", False),
        ("legitimate_high_correlation", False),
        ("legitimate_population_shift", False),
        ("clean_grouped_temporal", False),
    ]

    for cat, is_leaky in categories:
        for k in range(scenarios_per_category):
            s_rng = np.random.default_rng(seed * 1000 + len(records) + k)
            n_tr, n_te = 96, 36
            x0 = s_rng.normal(0.0, 1.0, n_tr + n_te)
            x1 = s_rng.normal(0.0, 1.0, n_tr + n_te)
            x2 = s_rng.normal(0.0, 1.0, n_tr + n_te)
            y_all = (0.8 * x0 + 0.7 * x1 + s_rng.normal(0.0, 0.5, n_tr + n_te) > 0.0).astype(int)

            X_tr = pd.DataFrame({"f0": x0[:n_tr], "f1": x1[:n_tr], "f2": x2[:n_tr]})
            X_te = pd.DataFrame({"f0": x0[n_tr:], "f1": x1[n_tr:], "f2": x2[n_tr:]})
            y_tr, y_te = y_all[:n_tr], y_all[n_tr:]

            kwargs: dict[str, Any] = {
                "X_test": X_te,
                "y_test": y_te,
                "non_temporal": True,
                "independent_entities": True,
                "preprocessors": [],
                "feature_selectors": [],
                "run_adversarial_check": False,
            }

            if cat == "simple_target_leakage":
                noise = s_rng.normal(0.0, 0.005 * (k % 3), size=n_tr + n_te)
                sig = y_all.astype(float) * (1.5 + 0.1 * k) + noise
                X_tr["leak_linear"] = sig[:n_tr]
                X_te["leak_linear"] = sig[n_tr:]
            elif cat == "nonlinear_target_leakage":
                if k % 3 == 0:
                    u = s_rng.normal(0.0, 1.5, n_tr + n_te)
                    y_nl = (u**2 < 1.2).astype(int)
                elif k % 3 == 1:
                    u = s_rng.normal(0.0, 1.0, n_tr + n_te)
                    y_nl = (u > 0.4).astype(int)
                else:
                    u = s_rng.normal(0.0, 1.0, n_tr + n_te)
                    y_nl = (np.sin(u * 2.0) > 0.0).astype(int)
                X_tr["u_nl"] = u[:n_tr]
                X_te["u_nl"] = u[n_tr:]
                y_tr, y_te = y_nl[:n_tr], y_nl[n_tr:]
                kwargs["y_test"] = y_te
            elif cat == "xor_higher_order_interactions":
                y_xor = ((x0 > 0) ^ (x1 > 0)).astype(int)
                y_tr, y_te = y_xor[:n_tr], y_xor[n_tr:]
                kwargs["y_test"] = y_te
            elif cat == "future_information_leakage":
                col_name = ["future_signal_lead1", "post_event_outcome", "next_day_value"][k % 3]
                X_tr[col_name] = s_rng.normal(size=n_tr)
                X_te[col_name] = s_rng.normal(size=n_te)
            elif cat == "duplicate_entities":
                m = 6 + (k % 5)
                X_te.iloc[:m] = X_tr.iloc[:m].values
            elif cat == "near_duplicate_rows":
                m = 6 + (k % 5)
                X_te.iloc[:m] = X_tr.iloc[:m].values + s_rng.normal(0.0, 2e-4, size=(m, 3))
            elif cat == "group_leakage":
                g_tr = np.array([f"E_{i % 24}" for i in range(n_tr)])
                g_te = np.array([f"E_{i % 24}" for i in range(n_te)])
                kwargs["independent_entities"] = False
                kwargs["groups"] = g_tr
                kwargs["groups_test"] = g_te
            elif cat == "panel_time_series_leakage":
                ts_all = pd.date_range("2026-01-01", periods=n_tr + n_te, freq="1h")
                # Out-of-order / reversed chronological split boundary
                kwargs["non_temporal"] = False
                kwargs["timestamps"] = ts_all[n_tr - 1 :: -1]
                kwargs["cv_strategy"] = "kfold"
            elif cat == "label_window_overlap":
                kwargs["non_temporal"] = False
                kwargs["timestamps"] = pd.date_range("2026-01-01", periods=n_tr, freq="1h")
                kwargs["cv_strategy"] = "walk_forward"
                kwargs["forecast_horizon"] = 3 + (k % 4)
            elif cat == "target_encoding_and_resampling":
                if k % 2 == 0:
                    cats = s_rng.choice(["A", "B", "C", "D", "E", "F"], size=n_tr)
                    df_tmp = pd.DataFrame({"dept": cats, "y": y_tr})
                    X_tr["dept"] = cats
                    X_tr["dept_te"] = df_tmp.groupby("dept")["y"].transform("mean").to_numpy()
                    X_te["dept"] = s_rng.choice(["A", "B", "C", "D", "E", "F"], size=n_te)
                    X_te["dept_te"] = 0.5
                else:
                    sc = StandardScaler().fit(X_tr.to_numpy())
                    kwargs["preprocessors"] = [sc]
            elif cat == "clean_iid_tabular":
                pass
            elif cat == "legitimate_high_correlation":
                # Strong valid linear predictor (~0.80 correlation) must warn at most, never fail!
                y_hc = (1.5 * x0 + 0.8 * x1 + s_rng.normal(0.0, 0.9, n_tr + n_te) > 0.0).astype(int)
                y_tr, y_te = y_hc[:n_tr], y_hc[n_tr:]
                kwargs["y_test"] = y_te
            elif cat == "legitimate_population_shift":
                # Covariate shift (+3.2 sigma) must warn/report distribution_shift, NOT fail as leakage contamination
                X_te = X_te + 3.2
                kwargs["X_test"] = X_te
                kwargs["run_adversarial_check"] = True
            elif cat == "clean_grouped_temporal":
                kwargs["non_temporal"] = False
                kwargs["independent_entities"] = False
                kwargs["timestamps"] = pd.date_range("2026-01-01", periods=n_tr, freq="1h")
                kwargs["cv_strategy"] = "purged_walk_forward"
                kwargs["forecast_horizon"] = 2
                kwargs["groups"] = np.array([f"TR_{i // 3}" for i in range(n_tr)])
                kwargs["groups_test"] = np.array([f"TE_{i // 3}" for i in range(n_te)])

            rep = auditor.audit(X_tr, y_tr, **kwargs)
            predicted_leaky = bool(rep.has_failures)
            records.append(
                {
                    "category": cat,
                    "expected_leaky": is_leaky,
                    "predicted_leaky": predicted_leaky,
                    "tp": int(is_leaky and predicted_leaky),
                    "fn": int(is_leaky and not predicted_leaky),
                    "fp": int((not is_leaky) and predicted_leaky),
                    "tn": int((not is_leaky) and not predicted_leaky),
                }
            )

    df_res = pd.DataFrame(records)
    per_category: dict[str, Any] = {}
    for cat, _ in categories:
        sub = df_res[df_res["category"] == cat]
        tp = int(sub["tp"].sum())
        fn = int(sub["fn"].sum())
        fp = int(sub["fp"].sum())
        tn = int(sub["tn"].sum())
        tot = len(sub)
        if sub["expected_leaky"].iloc[0]:
            rec = tp / max(1, tp + fn)
            lo, hi = _wilson_ci(tp, tp + fn)
            per_category[cat] = {
                "type": "positive_leaky",
                "count": tot,
                "tp": tp,
                "fn": fn,
                "recall": round(rec, 4),
                "recall_95ci": [lo, hi],
            }
        else:
            spec = tn / max(1, tn + fp)
            lo, hi = _wilson_ci(tn, tn + fp)
            per_category[cat] = {
                "type": "negative_clean",
                "count": tot,
                "tn": tn,
                "fp": fp,
                "specificity": round(spec, 4),
                "specificity_95ci": [lo, hi],
            }

    tot_tp = int(df_res["tp"].sum())
    tot_fn = int(df_res["fn"].sum())
    tot_fp = int(df_res["fp"].sum())
    tot_tn = int(df_res["tn"].sum())
    precision = tot_tp / max(1, tot_tp + tot_fp)
    recall = tot_tp / max(1, tot_tp + tot_fn)
    specificity = tot_tn / max(1, tot_tn + tot_fp)
    fdr = tot_fp / max(1, tot_tp + tot_fp)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)

    non_xor = df_res[df_res["category"] != "xor_higher_order_interactions"]
    nx_tp, nx_fn = int(non_xor["tp"].sum()), int(non_xor["fn"].sum())
    nx_recall = nx_tp / max(1, nx_tp + nx_fn)

    return {
        "total_scenarios": len(df_res),
        "positive_scenarios": tot_tp + tot_fn,
        "negative_scenarios": tot_tn + tot_fp,
        "overall_confusion_matrix": {"tp": tot_tp, "fn": tot_fn, "fp": tot_fp, "tn": tot_tn},
        "overall_metrics": {
            "precision": round(precision, 4),
            "recall_sensitivity": round(recall, 4),
            "recall_95ci": list(_wilson_ci(tot_tp, tot_tp + tot_fn)),
            "specificity": round(specificity, 4),
            "specificity_95ci": list(_wilson_ci(tot_tn, tot_tn + tot_fp)),
            "false_discovery_rate": round(fdr, 4),
            "f1": round(f1, 4),
            "detectable_non_xor_recall": round(nx_recall, 4),
            "detectable_non_xor_95ci": list(_wilson_ci(nx_tp, nx_tp + nx_fn)),
        },
        "per_category": per_category,
        "honest_known_miss_categories": [
            c for c, m in per_category.items() if m["type"] == "positive_leaky" and m["fn"] > 0
        ],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
