"""Comprehensive v0.9.0 acceptance tests for P0.1-P0.5 evidence correctness, purged nested CV,
structure-preserving permutations, immutable registry manifests, fail-closed suppressions,
non-PIL image NOT_EVALUATED handling, PanelTimeSeriesSplit, and the 200+ Leakage Challenge Suite."""

from __future__ import annotations

import builtins
import json

import numpy as np
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import veripattern
from veripattern import (
    ExperimentRecord,
    ExperimentRegistry,
    PanelTimeSeriesSplit,
    audit,
    audit_image_splits,
    audit_text_splits,
    export_evidence_bundle,
    load_veripattern_config,
    verify_evidence_bundle,
)
from veripattern.benchmarks import run_leakage_challenge_suite
from veripattern.packs.manager import TrustedKeyStore


def test_p01_fold_local_execution_attestation_never_falsely_claims_enforced():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"f0": rng.normal(size=50), "f1": rng.normal(size=50)})
    df["y"] = (0.8 * df["f0"] + 0.6 * df["f1"] > 0).astype(int)

    # 1. discover=False -> NOT_REQUESTED and fold_local_discovery_enforced must be False
    rep_nodisc = veripattern.analyze(df, target="y", discover=False, non_temporal=True, independent_entities=True)
    assert rep_nodisc.nested_execution_status == "NOT_REQUESTED"
    assert rep_nodisc.fold_local_discovery_enforced is False
    assert rep_nodisc.execution_attestation.nested_evaluation_requested is False

    # 2. Insufficient rows (< 10) -> SKIPPED and fold_local_discovery_enforced must be False
    rep_skip = veripattern.analyze(df.iloc[:8], target="y", discover=True, non_temporal=True, independent_entities=True)
    assert rep_skip.nested_execution_status == "SKIPPED"
    assert rep_skip.fold_local_discovery_enforced is False
    assert rep_skip.execution_attestation.incomplete_reasons

    # 3. Valid supervised nested run -> SUCCEEDED with full fold attestation
    rep_ok = veripattern.analyze(df, target="y", discover=True, non_temporal=True, independent_entities=True, n_splits=4)
    assert rep_ok.nested_execution_status == "SUCCEEDED"
    assert rep_ok.fold_local_discovery_enforced is True
    att = rep_ok.execution_attestation
    assert att.outer_folds_attempted == att.outer_folds_succeeded == 4
    assert att.folds_with_discovery == 4
    assert len(att.fold_pattern_ids) == 4
    assert len(att.attestation_digest) == 64


def test_p02_purged_walk_forward_label_end_times_panel_and_strict_task():
    rng = np.random.default_rng(17)
    n = 90
    ts = pd.date_range("2026-01-01", periods=n, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "label_end": ts + pd.Timedelta(hours=4),
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
            "future_ret": (rng.normal(size=n) > 0).astype(int),
        }
    )
    rep = veripattern.analyze(
        df,
        target="future_ret",
        task="classification",
        timestamp="timestamp",
        validation="purged_walk_forward",
        forecast_horizon=5,
        purge_samples=5,
        embargo_samples=2,
        label_end_times="label_end",
        n_splits=4,
    )
    assert rep.cv_strategy == "purged_walk_forward"
    assert rep.execution_attestation.purge_samples == 5
    assert rep.execution_attestation.embargo_samples == 2
    assert rep.execution_attestation.label_window_verified is True
    assert rep.transfer_report is not None and rep.transfer_report.purged_overlap_rows > 0

    with pytest.raises(ValueError, match="non_temporal=True"):
        veripattern.analyze(df, target="future_ret", validation="purged_walk_forward", non_temporal=True)
    with pytest.raises(ValueError, match="strict mode"):
        veripattern.analyze(
            df.assign(y_int=rng.integers(0, 5, size=n)),
            target="y_int",
            task="auto",
            strict_task=True,
            non_temporal=True,
            independent_entities=True,
        )

    # PanelTimeSeriesSplit + unsorted timestamp rejection & sort_timestamps=True mapping
    p_df = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-04", "2026-01-05"] * 4),
            "entity": [f"G{i // 5}" for i in range(20)],
            "x": rng.normal(size=20),
            "y": np.tile([0, 1, 0, 1, 0], 4),
        }
    )
    splitter_strict = PanelTimeSeriesSplit(n_splits=2, purge_samples=1, sort_timestamps=False)
    with pytest.raises(ValueError, match="monotonically sorted"):
        splitter_strict.split(p_df[["x"]], p_df["y"], groups=p_df["entity"], timestamps=p_df["ts"])

    splitter_sorted = PanelTimeSeriesSplit(n_splits=2, purge_samples=1, sort_timestamps=True)
    splits = splitter_sorted.split(p_df[["x"]], p_df["y"], groups=p_df["entity"], timestamps=p_df["ts"])
    assert splitter_sorted.last_meta_["sorted_by_timestamp"] is True
    assert all(p_df["ts"].iloc[tr].max() < p_df["ts"].iloc[te].min() for tr, te in splits)


def test_p03_structure_preserving_permutations_and_failure_accounting():
    rng = np.random.default_rng(21)
    n = 120
    groups = np.repeat(np.arange(15), 8)
    ts = pd.date_range("2026-01-01", periods=n, freq="1h")
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + rng.normal(0, 0.5, size=n) > 0).astype(int)
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=300))])

    rep_grp = audit(pipe, X, y, groups=groups, non_temporal=True, profile="permutation", n_jobs=1)
    assert rep_grp.permutation_report is not None
    assert rep_grp.permutation_report.permutation_strategy == "within_group"
    assert rep_grp.permutation_report.n_permutations == 19
    assert rep_grp.permutation_report.attainable_min_p_value == pytest.approx(0.05)

    rep_ts = audit(pipe, X, y, timestamps=ts, independent_entities=True, run_permutation_test=True, n_permutations=8, n_jobs=1)
    assert rep_ts.permutation_report is not None
    assert rep_ts.permutation_report.permutation_strategy == "circular_shift"
    assert any("attainable add-one p-value" in w.lower() for w in rep_ts.permutation_report.warnings)

    # No fake chance substitution when permutations fail inside estimator
    class _FailOnShuffleEst(ClassifierMixin, BaseEstimator):
        def fit(self, X_in, y_in):
            if np.sum(y_in[:5]) != int(np.sum(y[:5])):
                raise RuntimeError("simulated fold failure on permuted target")
            self._clf = LogisticRegression(max_iter=200).fit(X_in, y_in)
            self.classes_ = self._clf.classes_
            return self

        def predict(self, X_in):
            return self._clf.predict(X_in)

        def predict_proba(self, X_in):
            return self._clf.predict_proba(X_in)

        def get_params(self, deep=True):
            return {}

    rep_fail = audit(_FailOnShuffleEst(), X, y, run_permutation_test=True, n_permutations=6, n_jobs=1, non_temporal=True, independent_entities=True)
    assert rep_fail.permutation_report is not None
    assert rep_fail.permutation_report.n_failed_permutations == 6
    assert rep_fail.permutation_report.n_successful_permutations == 0
    assert rep_fail.permutation_report.passed is False


def test_p04_p05_immutable_registry_manifest_and_replay_contracts(tmp_path):
    rec = ExperimentRecord(dataset_id="d1", dataset_hash="abc")
    assert rec.leakage_status == "NOT_EVALUATED"
    assert rec.leakage_passed is None
    assert len(rec.source_tree_hash) == 64

    reg = ExperimentRegistry(tmp_path / "imm.db")
    reg.log_experiment(rec)
    with pytest.raises(ValueError, match="append-only immutable"):
        reg.log_experiment(rec)

    rev_id = reg.create_revision(rec.experiment_id, updates={"domain": "updated"}, reason="audit_correction")
    assert rev_id != rec.experiment_id
    assert reg.get_immutable_snapshot(rec.experiment_id).domain == "general"
    assert len(reg.get_events(rec.experiment_id)) >= 2

    rng = np.random.default_rng(5)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
    df["y"] = (0.7 * df["a"] + 0.7 * df["b"] > 0).astype(int)
    rep = veripattern.analyze(df, target="y", discover=False, non_temporal=True, independent_entities=True, registry=reg, experiment_name="exp1")
    assert rep.experiment_id is not None

    with pytest.raises(ValueError, match="Exact replay blocked"):
        reg.replay(rep.experiment_id, df.assign(a=df["a"] + 1.0))

    reeval = reg.re_evaluate(rep.experiment_id, df.assign(a=df["a"] + 1.0), reason="shift_probe")
    assert reeval["mode"] == "re_evaluate"
    reg.close()


def test_sec3_suppression_expiry_fail_closed_and_image_no_pil_not_evaluated(tmp_path, monkeypatch):
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text('[suppressions]\nduplicate_rows = { reason = "x", expires = "not-a-date" }\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid suppression expiry"):
        load_veripattern_config(bad_toml)

    expired_toml = tmp_path / "exp.toml"
    expired_toml.write_text('[suppressions]\nduplicate_rows = { reason = "x", owner = "ml", issue_ref = "VP-9", expires = "2020-01-01" }\n', encoding="utf-8")
    rng = np.random.default_rng(4)
    base = pd.DataFrame({"x": rng.normal(size=20), "z": rng.normal(size=20)})
    df_dup = pd.concat([base] * 2, ignore_index=True)
    rep_exp = audit(df_dup, y=(df_dup["x"] > 0).astype(int), config=expired_toml, non_temporal=True, independent_entities=True)
    assert rep_exp.has_failures is True and not rep_exp.leakage_report.suppressed_checks

    # Text coverage reporting
    txt_rep = audit_text_splits(["doc a", "doc b"], ["doc c", "doc d"], max_compare=1)
    assert txt_rep.perceptual_status == "PARTIAL"
    assert txt_rep.train_inspected_count == 1 and txt_rep.train_uninspected_count == 1

    # Image file audit must return NOT_EVALUATED when PIL is absent (never reshape encoded PNG bytes)
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    p1.write_bytes(b"\x89PNG\r\n\x1a\nfakepng1")
    p2.write_bytes(b"\x89PNG\r\n\x1a\nfakepng2")
    real_import = builtins.__import__

    def _no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("mock no pillow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pil)
    im_rep = audit_image_splits([p1], [p2])
    assert im_rep.perceptual_status == "NOT_EVALUATED"
    assert im_rep.passed is False


def test_sec4_sec5_challenge_suite_and_pinned_auditor_bundle(tmp_path):
    res = run_leakage_challenge_suite(scenarios_per_category=3, seed=42)
    assert res["total_scenarios"] == 42
    assert res["overall_metrics"]["specificity"] == 1.0
    assert "xor_higher_order_interactions" in res["honest_known_miss_categories"]

    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"f0": rng.normal(size=40), "f1": rng.normal(size=40)})
    df["y"] = (0.7 * df["f0"] + 0.7 * df["f1"] > 0).astype(int)
    rep = veripattern.analyze(df, target="y", discover=False, non_temporal=True, independent_entities=True)
    bdir = export_evidence_bundle(rep, tmp_path / "bundle", private_pem=priv_pem, signer_id="ext-auditor")

    # Publisher-only key rejected under require_pinned_auditor=True
    pub_only_store = TrustedKeyStore()
    pub_only_store.register_publisher("self-signer", pub_pem)
    ver_fail = verify_evidence_bundle(bdir, trusted_keys=pub_only_store, require_pinned_auditor=True)
    assert ver_fail.signature_verified is False

    # Registered independent auditor passes
    aud_store = TrustedKeyStore()
    aud_store.register_auditor("ext-auditor", pub_pem, credential_ref="SOC-AUDIT-01")
    ver_ok = verify_evidence_bundle(bdir, trusted_keys=aud_store, require_pinned_auditor=True)
    assert ver_ok.signature_verified is True
    assert json.loads((bdir / "evidence.json").read_text(encoding="utf-8"))["nested_execution_status"] == "NOT_REQUESTED"
