"""Comprehensive v0.8.0 tests covering non-linear proxy detection, target encoding, adversarial drift,
candidate inference, Pipeline permutation backstop, holdout reuse tracking, text/image splits,
PyTorch Lightning / HF callbacks, veripattern.toml, SARIF v2.1.0, Model Info Sheet, Polars, and CLI."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import veripattern
from veripattern import (
    ExperimentRegistry,
    audit,
    audit_image_splits,
    audit_text_splits,
    export_model_info_sheet,
    export_sarif,
    load_veripattern_config,
)
from veripattern.adapters.integrations import log_audit_to_mlflow, log_audit_to_wandb
from veripattern.adapters.ml_frameworks import HFTrainerLeakageCallback, PyTorchLightningLeakageCallback
from veripattern.pytest_plugin import pytest_addoption


class _StatefulMemorizingEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if y is not None and not hasattr(self, "_cache_"):
            y_arr = np.asarray(y, dtype=float)
            self._cache_ = {tuple(np.round(arr[i, :3], 5)): float(y_arr[i]) for i in range(len(arr))}
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        if hasattr(self, "_cache_"):
            col = np.array([self._cache_.get(tuple(np.round(r[:3], 5)), 0.5) for r in arr]).reshape(-1, 1)
            return np.hstack([arr, col])
        return arr


def test_nonlinear_threshold_quadratic_and_categorical_proxies_vs_real_datasets():
    rng = np.random.default_rng(7)
    sig = rng.normal(0.0, 1.0, 200)
    rep_thresh = audit(pd.DataFrame({"signal": sig, "aux": rng.normal(size=200)}), y=(sig > 0.5).astype(int), non_temporal=True, independent_entities=True)
    assert rep_thresh.has_failures is True
    assert any(c.check_id == "target_leakage" and c.status == "fail" for c in rep_thresh.leakage_report.checks)
    assert "signal" in rep_thresh.leakage_report.flagged_columns

    # Symmetric quadratic proxy with near-zero Pearson correlation (|r| ~ 0)
    u = rng.normal(0.0, 1.5, 220)
    y_quad = (u**2 < 1.2).astype(int)
    assert abs(np.corrcoef(u, y_quad)[0, 1]) < 0.25
    rep_quad = audit(pd.DataFrame({"u": u, "z": rng.normal(size=220)}), y=y_quad, non_temporal=True, independent_entities=True)
    assert rep_quad.has_failures is True
    assert "u" in rep_quad.leakage_report.flagged_columns

    # 1-to-1 categorical proxy code
    y_cat = rng.integers(0, 2, size=120)
    df_cat = pd.DataFrame({"x": rng.normal(size=120), "status_code": np.where(y_cat == 1, "FLAG_YES", "FLAG_NO")})
    rep_cat = audit(df_cat, y=y_cat, non_temporal=True, independent_entities=True)
    assert rep_cat.has_failures is True
    assert "status_code" in rep_cat.leakage_report.flagged_columns

    # Real Breast Cancer dataset must NOT false-fail (warns on strong clinical predictors cleanly)
    bc = load_breast_cancer(as_frame=True)
    rep_bc = audit(bc.frame, target="target", non_temporal=True, independent_entities=True)
    assert rep_bc.has_failures is False
    assert any(c.check_id == "target_leakage" and c.status == "warn" for c in rep_bc.leakage_report.checks)


def test_candidate_inference_prescaled_matrix_and_near_duplicates():
    bc = load_breast_cancer(as_frame=True)
    X_sc = StandardScaler().fit_transform(bc.data)
    rep_sc = audit(X_sc[:420], bc.target.iloc[:420], non_temporal=True, independent_entities=True)
    assert any(c.check_id == "global_preprocessing_leakage" and c.status == "warn" for c in rep_sc.leakage_report.checks)

    rng = np.random.default_rng(11)
    n = 80
    df_tr = pd.DataFrame(
        {
            "patient_id": [f"P_{i % 20}" for i in range(n)],
            "recorded_at": pd.date_range("2026-01-01", periods=n, freq="1h").astype(str),
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
        }
    )
    y_tr = (0.8 * df_tr["f0"] + 0.7 * df_tr["f1"] > 0).astype(int)
    df_te = df_tr.iloc[:20].copy()
    df_te["f0"] = df_te["f0"] + rng.normal(0.0, 1e-4, size=20)
    df_te["f1"] = df_te["f1"] + rng.normal(0.0, 1e-4, size=20)

    # Even with `groups=` and `timestamp=` omitted, VeriPattern infers candidates and flags entity overlap!
    rep_inf = audit(df_tr, y=y_tr, X_test=df_te)
    assert "patient_id" in rep_inf.leakage_report.inferred_group_candidates
    assert "recorded_at" in rep_inf.leakage_report.inferred_timestamp_candidates
    assert any(c.check_id == "group_overlap" and c.status == "fail" for c in rep_inf.leakage_report.checks)


def test_target_encoding_and_adversarial_drift():
    rng = np.random.default_rng(99)
    n = 300
    depts = rng.choice(["cardio", "ortho", "neuro", "onco", "derm", "endo"], size=n)
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({"dept": depts, "age": rng.normal(50, 10, n), "outcome": y})
    df["dept_rate_enc"] = df.groupby("dept")["outcome"].transform("mean")

    rep_kept = audit(df.iloc[:220], target="outcome", test_data=df.iloc[220:], non_temporal=True, independent_entities=True)
    assert any(c.check_id == "target_encoding_leakage" and c.status == "fail" for c in rep_kept.leakage_report.checks)

    rep_dropped = audit(df.drop(columns=["dept"]).iloc[:220], target="outcome", test_data=df.drop(columns=["dept"]).iloc[220:], non_temporal=True, independent_entities=True)
    assert any(c.check_id == "target_encoding_leakage" and c.status == "fail" for c in rep_dropped.leakage_report.checks)

    # Covariate shift (+3.5 sigma) flagged cleanly as distribution_shift (warn) without misbranding as contamination failure
    X_clean = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(0, 1, 100)})
    y_clean = (0.7 * X_clean["a"] + 0.7 * X_clean["b"] > 0).astype(int)
    X_shift = X_clean.iloc[:40].copy() + 3.5
    rep_drift = audit(X_clean, y_clean, X_test=X_shift, non_temporal=True, independent_entities=True)
    assert any(c.check_id == "adversarial_drift" and c.status == "warn" for c in rep_drift.leakage_report.checks)
    assert rep_drift.has_failures is False
    assert rep_drift.drift_assessment["distribution_shift"]["status"] == "severe"
    assert rep_drift.leakage_report.overlap_metrics["adversarial_drift_auc"] >= 0.9


def test_sklearn_pipeline_audit_and_label_permutation_backstop():
    rng = np.random.default_rng(12)
    X = rng.normal(0.0, 1.0, size=(160, 4))
    y = (X[:, 0] + rng.normal(0.0, 1.2, size=160) > 0.0).astype(int)

    clean_pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    rep_clean = audit(clean_pipe, X, y, cv=4, run_permutation_test=True, n_permutations=8, n_jobs=1, non_temporal=True, independent_entities=True)
    assert rep_clean.permutation_report is not None
    assert rep_clean.permutation_report.leak_suspected is False
    assert rep_clean.permutation_report.observed_cv_score > 0.65
    assert 0.35 <= rep_clean.permutation_report.permuted_cv_mean <= 0.65

    leaky_pipe = Pipeline([("mem", _StatefulMemorizingEncoder()), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    leaky_pipe.fit(X, y)
    rep_leaky = audit(leaky_pipe, X, y, cv=4, run_permutation_test=True, n_permutations=8, n_jobs=1, non_temporal=True, independent_entities=True)
    assert rep_leaky.has_failures is True
    assert rep_leaky.permutation_report is not None
    assert rep_leaky.permutation_report.leak_suspected is True
    assert (rep_leaky.permutation_report.prefit_optimism_gap or 0.0) > 0.05


def test_holdout_reuse_counter_and_non_tabular_callbacks(tmp_path):
    rng = np.random.default_rng(55)
    df_tr = pd.DataFrame({"f0": rng.normal(size=80), "f1": rng.normal(size=80)})
    df_tr["y"] = (0.7 * df_tr["f0"] + 0.7 * df_tr["f1"] > 0).astype(int)
    df_te = pd.DataFrame({"f0": rng.normal(size=30), "f1": rng.normal(size=30)})
    df_te["y"] = (0.7 * df_te["f0"] + 0.7 * df_te["f1"] > 0).astype(int)

    reg = ExperimentRegistry(tmp_path / "exp.db")
    for idx in range(5):
        veripattern.analyze(
            df_tr,
            target="y",
            test_data=df_te,
            discover=False,
            non_temporal=True,
            independent_entities=True,
            registry=reg,
            experiment_name=f"tune-{idx}",
            seed=42 + idx,
        )
    # 6th run against same holdout exceeds fail limit (>= 5)
    rep_6 = audit(df_tr, target="y", test_data=df_te, non_temporal=True, independent_entities=True, registry=reg)
    assert any(c.check_id == "holdout_reuse_leakage" and c.status == "fail" for c in rep_6.leakage_report.checks)
    assert rep_6.holdout_reuse_report and rep_6.holdout_reuse_report["reuse_count"] >= 5
    reg.close()

    # Text & image near-duplicate detection + PyTorch Lightning & HF Trainer callbacks
    txt_rep = audit_text_splits(
        ["Patient presents with chronic acute tachycardia and elevated troponin markers today."],
        ["Patient presents with chronic acute tachycardia and elevated troponin marker today!"],
        train_groups=["subj-1"],
        test_groups=["subj-1"],
    )
    assert txt_rep.has_failures is True
    assert txt_rep.near_duplicate_count >= 1
    assert txt_rep.group_overlap_count == 1

    img0 = rng.normal(0.0, 1.0, size=(32, 32))
    img_arr_tr = np.stack([img0, rng.normal(0.0, 1.0, size=(32, 32))])
    img_arr_te = np.stack([img0 * 1.05 + 0.01])
    img_rep = audit_image_splits(img_arr_tr, img_arr_te)
    assert img_rep.has_failures is True
    assert img_rep.near_duplicate_count >= 1

    cb_pl = PyTorchLightningLeakageCallback(fail_on_leakage=True)
    x_same = rng.normal(size=(16, 4))
    assert cb_pl.audit_dataloaders([(x_same,)], [(rng.normal(size=(16, 4)),)]).has_failures is False
    with pytest.raises(RuntimeError, match="PyTorchLightningLeakageCallback blocked"):
        cb_pl.audit_dataloaders([(x_same,)], [(x_same,)])

    cb_hf = HFTrainerLeakageCallback(fail_on_leakage=True)
    with pytest.raises(RuntimeError, match="HFTrainerLeakageCallback blocked"):
        cb_hf.on_train_begin(train_dataset=[{"text": "Repeated sample text A"}], eval_dataset=[{"text": "Repeated sample text A"}])


def test_toml_config_sarif_info_sheet_polars_jupyter_and_cli(tmp_path):
    cfg_p = tmp_path / "veripattern.toml"
    cfg_p.write_text(
        """
[thresholds]
stump_auc_fail_threshold = 0.99

[suppressions]
duplicate_rows = { reason = "Weighted resampling intentional for baseline benchmark", owner = "ml-lead", issue_ref = "VP-101", approved_by = "security", expires = "2029-12-31" }
""",
        encoding="utf-8",
    )
    cfg = load_veripattern_config(cfg_p)
    rng = np.random.default_rng(7)
    base = pd.DataFrame({"x": rng.normal(size=30), "z": rng.normal(size=30)})
    df_dup = pd.concat([base] * 2, ignore_index=True)
    y_dup = (0.7 * df_dup["x"] + 0.7 * df_dup["z"] > 0).astype(int)

    rep = audit(df_dup, y=y_dup, non_temporal=True, independent_entities=True, config=cfg)
    assert rep.leakage_report.suppressed_checks
    assert rep.leakage_report.suppressed_checks[0]["check_id"] == "duplicate_rows"

    # SARIF v2.1.0 + Model Info Sheet + Jupyter _repr_html_ + MLflow/W&B helpers
    sarif_p = tmp_path / "audit.sarif"
    sarif_doc = export_sarif(rep, sarif_p)
    assert sarif_doc["version"] == "2.1.0"
    assert sarif_p.exists() and json.loads(sarif_p.read_text(encoding="utf-8"))["runs"][0]["tool"]["driver"]["name"] == "VeriPattern"
    md_sheet = export_model_info_sheet(rep, fmt="markdown")
    assert "L1-L8 Leakage Taxonomy" in md_sheet
    assert "VeriPattern Leakage Audit" in rep._repr_html_()

    ml_logged: dict = {}

    class _MockLogger:
        def log_params(self, p): ml_logged["params"] = p
        def log_metrics(self, m): ml_logged["metrics"] = m
        def log(self, payload): ml_logged["wandb"] = payload

    log_audit_to_mlflow(rep, _MockLogger())
    log_audit_to_wandb(rep, _MockLogger())
    assert "leakage_assessment" in ml_logged["params"] and "veripattern/leakage_evidence_coverage_pct" in ml_logged["wandb"]

    # Duck-typed Polars/Arrow table + callable module checks + pytest plugin
    class _DuckPolars:
        def to_pandas(self):
            return base.assign(y=(0.7 * base["x"] + 0.7 * base["z"] > 0).astype(int))

    rep_pl = veripattern.audit(_DuckPolars(), target="y", non_temporal=True, independent_entities=True)
    assert rep_pl.sample_count == len(base)
    assert callable(veripattern.audit) and callable(veripattern.analyze)
    assert callable(pytest_addoption)

    # CLI audit & gate --format sarif
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app as cli_app

    csv_p = tmp_path / "audit_cli.csv"
    base.assign(y=(0.7 * base["x"] + 0.7 * base["z"] > 0).astype(int)).to_csv(csv_p, index=False)
    res_audit = CliRunner().invoke(
        cli_app,
        ["audit", str(csv_p), "--target", "y", "--non-temporal", "--independent-entities", "--sarif", str(tmp_path / "cli.sarif")],
    )
    assert res_audit.exit_code == 0, res_audit.output
    assert (tmp_path / "cli.sarif").exists()

    res_gate = CliRunner().invoke(
        cli_app,
        ["gate", str(csv_p), "--target", "y", "--format", "sarif"],
    )
    assert res_gate.exit_code == 0, res_gate.output
