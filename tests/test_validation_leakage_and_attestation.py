"""Regression tests for inside-fold imputation parity, strict chronological CV, 10-point leakage audit, and 4-tier replication attestation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

from veripattern import (
    ContextSpec,
    Modality,
    PatternDefinition,
    PatternEngine,
    PatternFamily,
    ReplicationEvidence,
    ReplicationTrustTier,
    VerificationState,
    audit_leakage,
    sign_replication_manifest,
)
from veripattern.detectors.base import PatternDetector
from veripattern.packs.manager import TrustedKeyStore, generate_ed25519_keypair


class _MedianSpyDetector(PatternDetector):
    detector_name = "veripattern.detector.spy.median.v1"
    supported_families = (PatternFamily.STATISTICAL,)
    supported_modalities = (Modality.TABULAR,)

    observed_mins: list[float] = []

    def transform(self, pattern: PatternDefinition, X):
        arr = np.asarray(X, dtype=float)
        if np.isnan(arr).any():
            raise AssertionError("Detector received NaN after fold imputer!")
        col_min = float(np.nanmin(arr[:, 0]))
        if col_min <= 40.0:
            raise AssertionError(f"Expected median-imputed values (>40.0), got {col_min} (zero-fill mismatch).")
        _MedianSpyDetector.observed_mins.append(col_min)
        return arr[:, :1]


def test_inside_fold_imputer_parity_never_zero_fills_detector_inputs():
    rng = np.random.default_rng(11)
    X = rng.normal(50.0, 2.0, size=(60, 3))
    y = (X[:, 0] > 50.0).astype(int)
    # Inject NaNs in column 0 so zero-fill (0.0) would differ dramatically from train-fold median (~50.0)
    X[::6, 0] = np.nan
    _MedianSpyDetector.observed_mins.clear()

    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-IMP-PARITY",
        name="Median Imputer Parity Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        context=ContextSpec(domain="imp_test", modality=Modality.TABULAR),
    )
    eng.register(pat)

    spy = _MedianSpyDetector()
    rep = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y,
        task_type="classification",
        cv_strategy="stratified",
        detector=spy,
        n_splits=3,
        seed=42,
    )
    assert rep.preprocessor_consistent is True
    assert len(_MedianSpyDetector.observed_mins) >= 6
    assert min(_MedianSpyDetector.observed_mins) > 40.0


def test_temporal_cv_enforces_monotonic_timestamps_and_boundary_isolation():
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(40, 3))
    y = (X[:, 0] > 0.0).astype(int)
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-TS-ORDER",
        name="Chronological Transfer Test",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
    )
    eng.register(pat)

    # 1. Unsorted timestamps must be rejected explicitly
    unsorted_ts = pd.date_range("2026-01-01", periods=40, freq="1h").to_list()
    unsorted_ts[10], unsorted_ts[25] = unsorted_ts[25], unsorted_ts[10]
    with pytest.raises(ValueError, match="not monotonically sorted"):
        eng.evaluate_transfer(
            pat.pattern_id,
            X,
            y,
            task_type="classification",
            cv_strategy="walk_forward",
            timestamps=unsorted_ts,
        )

    # 2. require_timestamps=True without timestamps rejects cleanly
    with pytest.raises(ValueError, match="require_timestamps=True"):
        eng.evaluate_transfer(
            pat.pattern_id,
            X,
            y,
            task_type="classification",
            cv_strategy="walk_forward",
            require_timestamps=True,
        )

    # 3. Duplicate timestamps at fold boundaries are isolated across train/test splits + sliding_walk_forward bounded
    dup_ts = pd.date_range("2026-01-01", periods=20, freq="1h").repeat(2)
    splits, strat, meta = eng.transfer._build_splits_with_meta(
        X,
        y,
        is_clf=True,
        groups=None,
        cv_strategy="sliding_walk_forward",
        n_splits=3,
        purge_samples=0,
        embargo_samples=0,
        seed=42,
        timestamps=dup_ts,
        max_train_size=10,
        group_timestamps=True,
    )
    assert strat == "sliding_walk_forward"
    assert meta["timestamps_verified"] is True
    for tr, te in splits:
        assert len(tr) <= 10
        assert set(pd.Series(dup_ts).iloc[tr].tolist()).isdisjoint(set(pd.Series(dup_ts).iloc[te].tolist()))


def test_10_point_leakage_auditor_catches_all_major_failure_modes():
    rng = np.random.default_rng(123)
    X_clean = pd.DataFrame(
        {
            "sensor_a": rng.normal(0.0, 1.0, 60),
            "sensor_b": rng.normal(0.0, 1.0, 60),
        }
    )
    X_te_clean = pd.DataFrame(
        {
            "sensor_a": rng.normal(0.0, 1.0, 20),
            "sensor_b": rng.normal(0.0, 1.0, 20),
        }
    )
    y_clean = (0.8 * X_clean["sensor_a"] + 0.7 * X_clean["sensor_b"] > 0).astype(int)
    partial_rep = audit_leakage(X_clean, y_clean)
    assert partial_rep.passed is False
    assert partial_rep.overall_assessment == "INSUFFICIENT_EVIDENCE"

    clean_rep = audit_leakage(
        X_clean,
        y_clean,
        X_test=X_te_clean,
        groups=[f"tr_g{i // 3}" for i in range(60)],
        groups_test=[f"te_g{i // 3}" for i in range(20)],
        preprocessors=[],
        feature_selectors=[],
        non_temporal=True,
    )
    assert clean_rep.passed is True
    assert clean_rep.overall_assessment == "NO_KNOWN_ISSUES"
    assert len(clean_rep.checks) == 12

    # Contaminated train/test with target proxy, future column, row overlap, group overlap, prefitted scaler & selector, cloned sample
    X_dirty = X_clean.copy()
    X_dirty["leaked_outcome"] = y_clean.astype(float)
    X_dirty["future_temp_lead1"] = rng.normal(size=60)
    X_test_dirty = X_dirty.iloc[:5].copy()

    fitted_scaler = StandardScaler().fit(X_clean.to_numpy())
    fitted_selector = SelectKBest(f_classif, k=1).fit(X_clean.to_numpy(), y_clean)

    dirty_rep = audit_leakage(
        X_dirty,
        y_clean,
        X_test=X_test_dirty,
        groups=[f"g{i // 2}" for i in range(60)],
        groups_test=["g0", "g1", "g99", "g98", "g97"],
        timestamps=list(reversed(pd.date_range("2026-01-01", periods=60, freq="1h"))),
        preprocessors=[fitted_scaler],
        feature_selectors=[fitted_selector],
        forecast_horizon=0,
    )
    assert dirty_rep.passed is False
    assert dirty_rep.risk_level == "critical"
    failed_ids = {c.check_id for c in dirty_rep.checks if c.status == "fail"}
    assert {
        "target_leakage",
        "future_leakage",
        "train_test_overlap",
        "group_overlap",
        "global_preprocessing_leakage",
        "feature_selection_leakage",
        "oversampling_leakage",
    }.issubset(failed_ids)


def test_four_tier_replication_attestation_and_strict_gate():
    rng = np.random.default_rng(21)
    eng = PatternEngine(":memory:")
    x1 = rng.normal(0, 1, 60)
    ds1 = eng.ingest(pd.DataFrame({"a": x1, "b": 2.0 * x1 + rng.normal(0, 0.2, 60)}), domain="att", dataset_id="d1", source_id="s1")
    cand = next(c for c in eng.discover(ds1, algorithms=["statistical"]) if c.pattern.pattern_type == "bivariate_association")
    eng.register(cand)

    x2 = rng.normal(0, 1, 60)
    ds2 = eng.ingest(pd.DataFrame({"a": x2, "b": 2.0 * x2 + rng.normal(0, 0.2, 60)}), domain="att", dataset_id="d2", source_id="s2")

    # Unattested caller-asserted / unverified fails strict cryptographic gate
    unattested_rep = ReplicationEvidence(
        dataset_id="d2",
        dataset_hash=ds2.dataset_hash,
        source_id="s2",
        cohort_id="c2",
        independence_method="verified_cohort",
        is_independent_replication=True,
    )
    rec_strict_fail = eng.evaluate(cand.pattern, dataset=ds2, replication=unattested_rep, require_cryptographic_attestation=True, seed=21)
    assert rec_strict_fail.trust_tier == ReplicationTrustTier.ISSUER_IDENTIFIED
    assert "requires_cryptographic_attestation" in rec_strict_fail.failed_gates
    assert cand.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # Valid external auditor key registered via register_auditor grants INDEPENDENTLY_AUDITED and VERIFIED!
    priv_aud, pub_aud = generate_ed25519_keypair()
    ts = TrustedKeyStore()
    ts.register_auditor("auditor.external", pub_aud)
    signed_rep = sign_replication_manifest(unattested_rep, private_pem=priv_aud, issuer_id="s2", auditor_id="auditor.external")
    assert signed_rep.trust_tier != ReplicationTrustTier.INDEPENDENTLY_AUDITED  # Signing alone never self-audits
    tampered = signed_rep.model_copy(update={"cohort_id": "forged_cohort"})
    rec_tamper = eng.evaluate(cand.pattern, dataset=ds2, replication=tampered, trusted_keys=ts, require_cryptographic_attestation=True, seed=21)
    assert rec_tamper.leakage_checks["manifest_attestation_valid"] is False
    assert cand.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # Valid external auditor signature grants INDEPENDENTLY_AUDITED and VERIFIED!
    rec_ok = eng.evaluate(cand.pattern, dataset=ds2, replication=signed_rep, trusted_keys=ts, require_cryptographic_attestation=True, seed=21)
    assert rec_ok.trust_tier == ReplicationTrustTier.INDEPENDENTLY_AUDITED
    assert rec_ok.replication_status == "INDEPENDENCE_VERIFIED"
    assert cand.pattern.lifecycle.verification_state == VerificationState.VERIFIED
