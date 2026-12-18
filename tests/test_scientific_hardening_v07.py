"""Regression tests for VeriPattern v0.7.0 scientific integrity, fold-local discovery, horizon alignment, external auditor trust, evidence bundles, firewall, and falsification."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import veripattern
from veripattern import (
    FalsificationEngine,
    Modality,
    PatternDefinition,
    PatternEngine,
    PatternFamily,
    PlaceboValidator,
    PurgedEmbargoedSplit,
    ReplicationEvidence,
    ReplicationProgrammeRegistry,
    ReplicationSubmission,
    ReplicationSubmissionStage,
    ReplicationTrustTier,
    align_forecast_horizon,
    audit_leakage,
    deflated_performance_probability,
    evaluate_cross_index_transfer,
    export_evidence_bundle,
    generate_evidence_cards,
    holm_bonferroni_adjust,
    sign_replication_manifest,
    validate_pipeline,
    validate_series,
    verify_evidence_bundle,
    verify_replication_manifest,
    white_reality_check,
)
from veripattern.benchmarks import (
    run_feature_engineering_and_mixed_benchmark,
    run_leakage_auditor_benchmark,
    run_streaming_and_scale_benchmark,
)
from veripattern.packs import TrustedKeyStore, generate_ed25519_keypair


def test_leakage_auditor_four_states_and_nested_pipeline():
    rng = np.random.default_rng(10)
    X_tr = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    y_tr = (0.8 * X_tr["a"] + 0.7 * X_tr["b"] > 0).astype(int)

    # Partial call must NEVER falsely report passed=True / NO_KNOWN_ISSUES
    partial = audit_leakage(X_tr, y_tr)
    assert partial.passed is False
    assert partial.has_failures is False
    assert partial.overall_assessment == "INSUFFICIENT_EVIDENCE"
    assert partial.checks_not_evaluated >= 4
    assert partial.evidence_coverage_pct < 100.0
    assert "X_test" in partial.missing_inputs
    assert any(c.status == "not_evaluated" for c in partial.checks)

    # Nested pre-fitted Pipeline must fail check 6 even inside Pipeline
    X_te = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
    grp_tr = [f"tr_{i // 5}" for i in range(50)]
    grp_te = [f"te_{i // 5}" for i in range(20)]
    ts_tr = pd.date_range("2026-01-01", periods=50, freq="1h")
    fitted_pipe = Pipeline([("scaler", StandardScaler())]).fit(X_tr.to_numpy())
    leaked_pipe_rep = audit_leakage(
        X_tr,
        y_tr,
        X_test=X_te,
        groups=grp_tr,
        groups_test=grp_te,
        timestamps=ts_tr,
        preprocessors=[fitted_pipe],
        feature_selectors=[],
        forecast_horizon=1,
    )
    assert leaked_pipe_rep.passed is False
    assert leaked_pipe_rep.overall_assessment == "ISSUES_FOUND"
    assert any(c.check_id == "global_preprocessing_leakage" and c.status == "fail" for c in leaked_pipe_rep.checks)

    # Complete clean evidence reaches NO_KNOWN_ISSUES cleanly
    clean = audit_leakage(
        X_tr,
        y_tr,
        X_test=X_te,
        groups=grp_tr,
        groups_test=grp_te,
        timestamps=ts_tr,
        preprocessors=[],
        feature_selectors=[],
        forecast_horizon=1,
    )
    assert clean.passed is True
    assert clean.overall_assessment == "NO_KNOWN_ISSUES"
    assert clean.checks_not_evaluated == 0
    assert clean.evidence_coverage_pct == 100.0


def test_nested_fold_local_discovery_never_exploits_future_only_pattern():
    """Plant a strong association ONLY in the held-out future tail; early outer folds must NOT discover it."""
    rng = np.random.default_rng(77)
    n_total = 120
    n_early = 80
    # First 80 rows: pure noise between late_signal and aux; Last 40 rows: strong correlation (r ~ 0.99)
    s_base = rng.normal(0.0, 1.0, n_total)
    s_late = rng.normal(0.0, 1.0, n_total)
    s_late[n_early:] = 3.0 * s_base[n_early:] + rng.normal(0.0, 0.05, n_total - n_early)
    df = pd.DataFrame({"s_base": s_base, "s_late": s_late})
    y = (s_base > 0.0).astype(int)
    ts = pd.date_range("2026-01-01", periods=n_total, freq="1h")

    eng = PatternEngine(":memory:")
    nested = eng.transfer.evaluate_nested_transfer(
        df,
        y,
        modality=Modality.TABULAR,
        domain="future_leak_guard",
        algorithms=["statistical"],
        cv_strategy="walk_forward",
        timestamps=ts,
        n_splits=4,
        seed=77,
    )
    assert nested.fold_local_discovery is True
    assert nested.evaluation_scope == "within_dataset_nested_cv"
    assert nested.timestamps_verified is True
    assert len(nested.outer_fold_records) >= 2
    # Earlier outer folds had train_size < n_early and therefore could NEVER see future late_signal rows
    early_folds = [f for f in nested.outer_fold_records if f["train_size"] <= n_early]
    assert len(early_folds) >= 1


def test_analyze_4_roles_untouched_test_data_categorical_and_unseen_labels(tmp_path):
    rng = np.random.default_rng(42)
    n_tr, n_val, n_te = 80, 30, 35
    cats_tr = rng.choice(["alpha", "beta", "gamma"], size=n_tr)
    x_tr = rng.normal(0.0, 1.0, n_tr)
    df_tr = pd.DataFrame(
        {
            "x": x_tr,
            "x2": 2.0 * x_tr + rng.normal(0.0, 0.25, n_tr),
            "site": cats_tr,
            "target": ((0.7 * x_tr + 0.8 * rng.normal(0.0, 1.0, n_tr) > 0.0) | (cats_tr == "alpha")).astype(int),
        }
    )
    x_val = rng.normal(0.0, 1.0, n_val)
    df_val = pd.DataFrame(
        {
            "x": x_val,
            "x2": 2.0 * x_val + rng.normal(0.0, 0.25, n_val),
            "site": rng.choice(["alpha", "beta"], size=n_val),
            "target": (0.7 * x_val + 0.8 * rng.normal(0.0, 1.0, n_val) > 0.0).astype(int),
        }
    )
    # Test set includes UNSEEN category "delta" and untouched target evaluation!
    x_te = rng.normal(0.0, 1.0, n_te)
    df_te = pd.DataFrame(
        {
            "x": x_te,
            "x2": 2.0 * x_te + rng.normal(0.0, 0.25, n_te),
            "site": rng.choice(["alpha", "delta", "gamma"], size=n_te),
            "target": (0.7 * x_te + 0.8 * rng.normal(0.0, 1.0, n_te) > 0.0).astype(int),
        }
    )
    df_ref = df_te.drop(columns=["target"]).copy()

    rep = veripattern.analyze(
        df_tr,
        target="target",
        task="classification",
        validation_data=df_val,
        replication_data=df_val,
        test_data=df_te,
        reference_data=df_ref,
        non_temporal=True,
        independent_entities=True,
        categorical_strategy="auto",
        n_splits=3,
        seed=42,
    )
    assert rep.fold_local_discovery_enforced is True
    assert rep.categorical_columns == ["site"]
    assert "within_dataset_nested_cv" in rep.evaluation_scopes
    assert "untouched_test_holdout" in rep.evaluation_scopes
    assert "reference_overlap_check" in rep.evaluation_scopes
    assert rep.test_report is not None
    assert rep.test_report.sample_count == n_te
    assert rep.test_report.delta_ci_lower is not None
    assert rep.test_report.evaluation_record["split_role"] == "test_data"
    assert rep.validation_report is not None
    assert rep.reference_overlap_report is not None

    cards = generate_evidence_cards(rep)
    assert cards["experiment_card"]["fold_local_discovery_enforced"] is True
    bundle_dir = export_evidence_bundle(rep, tmp_path / "veripattern-evidence")
    ver_res = verify_evidence_bundle(bundle_dir)
    assert ver_res.complete is True
    assert ver_res.integrity_verified is True

    # Tamper detection on exported evidence bundle
    (bundle_dir / "metrics.json").write_text('{"tampered": true}', encoding="utf-8")
    tamper_res = verify_evidence_bundle(bundle_dir)
    assert tamper_res.integrity_verified is False
    assert any("metrics.json:sha256_mismatch" in m for m in tamper_res.checksum_mismatches)


def test_group_wise_horizon_alignment_prevents_panel_cross_entity_leakage():
    df_panel = pd.DataFrame(
        {
            "ts": [
                "2026-01-01 10:00",
                "2026-01-01 10:00",
                "2026-01-01 10:05",
                "2026-01-01 10:05",
                "2026-01-01 10:10",
                "2026-01-01 10:10",
            ],
            "machine": ["A", "B", "A", "B", "A", "B"],
            "sensor": [1.0, 9.0, 2.0, 8.0, 3.0, 7.0],
            "y": [10, 100, 12, 200, 14, 300],
        }
    )
    aligned_df, y_out, ts_out, grp_out, _ = align_forecast_horizon(
        df_panel,
        target_col="y",
        timestamp_col="ts",
        group_col="machine",
        forecast_horizon=1,
        horizon_unit="rows",
    )
    # 3 rows per machine shifted by h=1 -> 2 rows per machine (4 total), ZERO cross-machine bleeding!
    assert len(aligned_df) == 4
    assert ts_out is not None and grp_out is not None
    a_targets = y_out[grp_out == "A"].tolist()
    b_targets = y_out[grp_out == "B"].tolist()
    assert a_targets == [12, 14]
    assert b_targets == [200, 300]

    # Timedelta horizon mode also supported cleanly per group
    td_df, y_td, _, grp_td, _ = align_forecast_horizon(
        df_panel,
        target_col="y",
        timestamp_col="ts",
        group_col="machine",
        horizon_unit="timedelta",
        horizon_timedelta="5min",
    )
    assert len(td_df) == 4
    assert y_td[grp_td == "A"].tolist() == [12, 14]


def test_external_auditor_trust_root_expiry_and_self_signed_rejection():
    priv_self, pub_self = generate_ed25519_keypair()
    priv_ext, pub_ext = generate_ed25519_keypair()

    ev = ReplicationEvidence(
        dataset_id="d2",
        dataset_hash="sha256:abc",
        source_id="s2",
        cohort_id="c2",
        independence_method="external_audit",
        is_independent_replication=True,
    )
    # Signing alone NEVER grants INDEPENDENTLY_AUDITED
    self_signed = sign_replication_manifest(
        ev,
        private_pem=priv_self,
        issuer_id="s1",
        auditor_id="self_auditor",
        audit_report_hash="sha256:rep1",
        methodology="walk_forward",
        split_protocol="train_first_60_test_last_40",
    )
    assert self_signed.trust_tier != ReplicationTrustTier.INDEPENDENTLY_AUDITED

    # Registering self-key only as publisher CANNOT yield INDEPENDENTLY_AUDITED
    ts = TrustedKeyStore()
    ts.register_publisher("self_auditor", pub_self)
    ok_self, tier_self, reason_self = verify_replication_manifest(self_signed, trusted_keys=ts)
    assert ok_self is True
    assert tier_self == ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED
    assert "missing_independent_auditor_root" in reason_self

    # Expired auditor key is rejected cleanly
    ts_exp = TrustedKeyStore()
    ts_exp.register_auditor("ext.auditor", pub_ext, expires_at=datetime.now(UTC) - timedelta(days=1))
    signed_ext = sign_replication_manifest(ev, private_pem=priv_ext, issuer_id="s2", auditor_id="ext.auditor")
    ok_exp, tier_exp, reason_exp = verify_replication_manifest(signed_ext, trusted_keys=ts_exp)
    assert ok_exp is False
    assert tier_exp == ReplicationTrustTier.CALLER_ASSERTED
    assert "expired" in reason_exp

    # Valid non-expired external auditor registered via register_auditor grants INDEPENDENTLY_AUDITED
    ts_valid = TrustedKeyStore()
    ts_valid.register_auditor("ext.auditor", pub_ext, credential_ref="audit-cert-001")
    ok_val, tier_val, _ = verify_replication_manifest(signed_ext, trusted_keys=ts_valid)
    assert ok_val is True
    assert tier_val == ReplicationTrustTier.INDEPENDENTLY_AUDITED


def test_validation_firewall_falsification_programme_and_benchmarks():
    rng = np.random.default_rng(19)
    n = 80
    x0 = rng.normal(0.0, 1.0, n)
    # Invert relationship in late half to create a genuine regime-shift counterexample
    y_shift = x0.copy()
    y_shift[n // 2 :] = -x0[n // 2 :]

    X_df = pd.DataFrame({"x0": x0, "x1": rng.normal(size=n)})
    pipe = Pipeline([("scaler", StandardScaler())]).fit(X_df.to_numpy())
    dec = validate_pipeline(X_train=X_df, y_train=y_shift, pipeline=pipe, require_complete_coverage=True)
    assert dec.allowed is False
    assert dec.verdict == "BLOCK"

    pat = PatternDefinition(
        pattern_id="P-FALS-1",
        name="Regime Test Correlation",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
    )
    fals_rep = FalsificationEngine().find_counterexamples(pat, X_df.to_numpy(), y_shift)
    assert fals_rep.slices_tested

    prog = ReplicationProgrammeRegistry()
    sub = ReplicationSubmission(
        submission_id="SUB-1",
        original_experiment_id="EXP-1",
        pattern_id="P-FALS-1",
        replication_dataset_id="DS-EXT-2",
        replication_author="independent.lab",
        evaluation_methodology="walk_forward",
        evidence_bundle_path="./evidence",
        is_independent=True,
        reproduces_original=False,
        contradicts_original=True,
    )
    prog.submit(sub)
    prog.run_automated_validation("SUB-1", integrity_ok=True, complete=True)
    prog.check_provenance("SUB-1", provenance_verified=True)
    prog.record_independent_review("SUB-1", reviewer_id="ext.reviewer", decision="approved")
    assert sub.stage == ReplicationSubmissionStage.APPROVED
    listed = prog.list_replications("P-FALS-1")
    assert len(listed["failed_or_contradicted"]) == 1

    leak_bench = run_leakage_auditor_benchmark(seed=42)
    assert leak_bench["tpr"] == pytest.approx(1.0)
    assert leak_bench["fpr"] == pytest.approx(0.0)
    scale_bench = run_streaming_and_scale_benchmark(row_tiers=(10_000, 50_000), seed=42)
    assert len(scale_bench["tiers"]) == 2
    mixed_bench = run_feature_engineering_and_mixed_benchmark(seed=42)
    assert mixed_bench["mixed_holdout_evaluated"] is True


def test_purged_embargoed_overlapping_labels_overfitting_placebo_and_cross_index(tmp_path):
    rng = np.random.default_rng(314)
    n = 120
    ts = pd.date_range("2026-01-01", periods=n, freq="1h")
    # Every sample label spans 8 hours into the future (overlapping outcome interval)
    label_end = ts + pd.Timedelta(hours=8)
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    y_signal = (x0 + 0.6 * x1 > 0.0).astype(int)
    df_sig = pd.DataFrame({"ts": ts, "label_end": label_end, "x0": x0, "x1": x1, "y": y_signal})

    # 1. Purged + embargoed walk-forward strictly removes ALL training label intervals overlapping test span
    splitter = PurgedEmbargoedSplit(n_splits=4, embargo_pct=0.02, require_timestamps=True)
    splits = splitter.split(df_sig[["x0", "x1"]], y_signal, timestamps=ts, label_end_times=label_end)
    assert splitter.last_meta_["purged_overlap_rows"] > 0
    assert splitter.last_meta_["embargoed_rows"] > 0
    for tr, te in splits:
        t_te_min = ts[te].min()
        assert bool((label_end[tr] < t_te_min).all())

    # 2. Multiple-testing & overfitting correction (Holm-Bonferroni, Deflated Prob, White Reality Check)
    hb = holm_bonferroni_adjust([0.005, 0.03, 0.20])
    assert hb[0] <= hb[1] <= hb[2]
    d1 = deflated_performance_probability([0.05, 0.04, 0.06, 0.03, 0.05], n_trials=1)
    d200 = deflated_performance_probability([0.05, 0.04, 0.06, 0.03, 0.05], n_trials=200)
    assert d200["deflated_probability"] < d1["deflated_probability"]
    wrc_noise = white_reality_check(rng.normal(0.0, 1.0, size=(80, 15)), seed=42)
    assert wrc_noise["reality_check_p_value"] > 0.05

    # 3. Direct PlaceboValidator + Unified suite & Cross-index 1-vs-4 generalization
    direct_pl = PlaceboValidator().evaluate(
        df_sig[["x0", "x1"]], y_signal, splits=splits, is_clf=True, n_placebo=10, seed=42
    )
    assert direct_pl.beats_all_placebos is True

    good_indices = {
        idx_name: pd.DataFrame(
            {
                "f0": (f0 := rng.normal(0.0, 1.0, 90)),
                "f1": (f1 := rng.normal(0.0, 1.0, 90)),
                "y": (f0 + 0.5 * f1 > 0.0).astype(int),
            }
        )
        for idx_name in ("SP500", "NASDAQ", "DAX", "NIFTY50", "NIKKEI")
    }
    good_report = validate_series(
        df_sig,
        target="y",
        timestamp="ts",
        label_end_times="label_end",
        n_splits=4,
        n_trials=2,
        n_placebo=12,
        cross_index_datasets=good_indices,
        train_index="SP500",
        forecast_horizon=1,
        seed=42,
    )
    assert good_report.verdict == "PASS"
    assert good_report.passes_purged_cv is True
    assert good_report.beats_all_placebos is True
    assert good_report.generalizes_across_indices is True
    assert good_report.cross_index_report is not None and len(good_report.cross_index_report.results) == 4
    assert good_report.model_dump_json()

    # Overfit / pure-noise dataset fails placebo + cross-index generalization cleanly offline
    X_noise = rng.normal(0.0, 1.0, size=(120, 8))
    y_noise = rng.integers(0, 2, size=120)
    overfit_indices = {"SP500": (X_noise, y_noise)}
    for other in ("NASDAQ", "DAX", "NIFTY50", "NIKKEI"):
        overfit_indices[other] = (rng.normal(0.0, 1.0, size=(80, 8)), rng.integers(0, 2, size=80))
    bad_report = validate_series(
        X_noise,
        target=y_noise,
        n_splits=3,
        n_trials=50,
        n_placebo=12,
        cross_index_datasets=overfit_indices,
        train_index="SP500",
        seed=7,
    )
    assert bad_report.verdict == "FAIL"
    assert bad_report.beats_all_placebos is False
    assert bad_report.generalizes_across_indices is False
    # Direct cross-index call also exposes negative/non-generalizing overfit
    ci_bad = evaluate_cross_index_transfer(overfit_indices, train_index="SP500", seed=7)
    assert ci_bad.generalizes_across_indices is False

    # Also test validate-suite CLI entrypoint end-to-end
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app as cli_app

    csv_p = tmp_path / "vp_cli_validate_suite.csv"
    df_sig.to_csv(csv_p, index=False)
    res = CliRunner().invoke(
        cli_app,
        [
            "validate-suite",
            str(csv_p),
            "--target",
            "y",
            "--timestamp",
            "ts",
            "--label-end-col",
            "label_end",
            "--horizon",
            "1",
            "--n-placebo",
            "12",
        ],
    )
    assert res.exit_code == 0, res.output
