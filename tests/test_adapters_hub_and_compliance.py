"""Tests for live XGBoost/LightGBM/PyTorch/Polars adapters, Hub moderation lifecycle, and compliance exporter."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import veripattern
from veripattern.adapters import (
    LightGBMPatternAdapter,
    PyTorchTabularClassifier,
    PyTorchTabularRegressor,
    XGBoostPatternAdapter,
    dataframe_to_pandas,
    run_pipeline_validation_step,
)
from veripattern.core.models import ContextSpec, Modality, PatternDefinition, PatternFamily, VisibilityTier
from veripattern.packs import HubListingStatus, PatternHubCatalog, TrustedKeyStore, generate_ed25519_keypair
from veripattern.privacy import export_compliance_evidence_bundle
from veripattern.sdk import PatternEngine


def test_live_xgboost_adapter_inside_cv_folds():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(17)
    X = rng.normal(0.0, 1.0, size=(80, 4))
    y_clf = (X[:, 0] + X[:, 1] > 0.0).astype(int)
    df_clf = pd.DataFrame(X, columns=["a", "b", "c", "d"])

    eng = PatternEngine(":memory:")
    ds = eng.ingest(df_clf, modality=Modality.TABULAR, domain="ml_adapters")
    cands = eng.discover(ds, algorithms=["statistical"])
    pats = [c.pattern for c in cands] or [
        PatternDefinition(
            pattern_id="P-ADAPT-XGB",
            name="Adapter Stat Pattern",
            pattern_family=PatternFamily.STATISTICAL,
            pattern_type="bivariate_association",
            context=ContextSpec(domain="ml_adapters", modality=Modality.TABULAR),
        )
    ]
    for p in pats:
        eng.register(p)

    assert XGBoostPatternAdapter.is_available() is True
    pipe_xgb = XGBoostPatternAdapter.build_pipeline(pats, is_clf=True, random_state=17).fit(X, y_clf)
    assert pipe_xgb.score(X, y_clf) >= 0.7
    rep_xgb = eng.evaluate_transfer(
        pats[0].pattern_id,
        X,
        y_clf,
        task_type="classification",
        estimator=XGBoostPatternAdapter.default_estimator(is_clf=True, random_state=17),
        n_splits=3,
        seed=17,
    )
    assert "XGBClassifier" in rep_xgb.estimator_used


def test_live_lightgbm_adapter_inside_cv_folds():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(17)
    X = rng.normal(0.0, 1.0, size=(80, 4))
    y_clf = (X[:, 0] + X[:, 1] > 0.0).astype(int)
    df_clf = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df_clf["label"] = y_clf

    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-ADAPT-LGB",
        name="Adapter LightGBM Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        context=ContextSpec(domain="ml_adapters", modality=Modality.TABULAR),
    )
    eng.register(pat)

    assert LightGBMPatternAdapter.is_available() is True
    pipe_lgb = LightGBMPatternAdapter.build_pipeline([pat], is_clf=True, random_state=17).fit(X, y_clf)
    assert pipe_lgb.score(X, y_clf) >= 0.7
    rep_analyze = veripattern.analyze(
        df_clf,
        target="label",
        task="classification",
        estimator="lightgbm",
        non_temporal=True,
        independent_entities=True,
        n_splits=3,
        seed=17,
    )
    assert rep_analyze.leakage_report.has_failures is False


def test_live_pytorch_adapter_inside_cv_folds():
    pytest.importorskip("torch")
    rng = np.random.default_rng(17)
    X = rng.normal(0.0, 1.0, size=(80, 4))
    y_clf = (X[:, 0] + X[:, 1] > 0.0).astype(int)
    y_reg = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.2, 80)

    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-ADAPT-PT",
        name="Adapter PyTorch Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        context=ContextSpec(domain="ml_adapters", modality=Modality.TABULAR),
    )
    eng.register(pat)

    pt_clf = PyTorchTabularClassifier(epochs=20, random_state=17)
    rep_pt = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y_clf,
        task_type="classification",
        eval_metric="roc_auc",
        estimator=pt_clf,
        n_splits=3,
        seed=17,
    )
    assert rep_pt.estimator_used == "PyTorchTabularClassifier"

    pt_reg = PyTorchTabularRegressor(epochs=20, random_state=17)
    rep_pt_reg = eng.evaluate_transfer(
        pat.pattern_id,
        X,
        y_reg,
        task_type="regression",
        eval_metric="rmse",
        estimator=pt_reg,
        n_splits=3,
        seed=17,
    )
    assert rep_pt_reg.estimator_used == "PyTorchTabularRegressor"


def test_dataframe_conversion_and_pipeline_step_hook():
    class _StubArrowOrPolars:
        def to_pandas(self):
            return pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], "y": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]})

    converted = dataframe_to_pandas(_StubArrowOrPolars())
    assert isinstance(converted, pd.DataFrame)
    out = run_pipeline_validation_step(converted, target="y", domain="airflow_step")
    assert out["domain"] == "airflow_step"
    assert out["experiment_id"] is not None


def test_hub_moderation_state_machine_and_quarantine():
    priv, pub = generate_ed25519_keypair()
    ts = TrustedKeyStore()
    ts.register_publisher("pub.hub", pub)

    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-HUB-1",
        name="Clean Verified Hub Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        visibility=VisibilityTier.PUBLIC,
    )
    pack = eng.packs.create_pack("hub.demo", "Hub Demo Pack", [pat], publisher_id="pub.hub", ed25519_private_pem=priv)

    hub = PatternHubCatalog()
    listing = hub.submit(pack)
    assert listing.status == HubListingStatus.SUBMITTED

    listing = hub.scan_and_verify("hub.demo", "1.0.0", trusted_keys=ts)
    assert listing.status == HubListingStatus.SECURITY_SCANNED
    assert listing.security_scan_passed is True
    assert listing.signature_verified is True

    listing = hub.approve_verified("hub.demo", "1.0.0", reviewer="maintainer-1")
    assert listing.status == HubListingStatus.VERIFIED
    assert hub.install_verified("hub.demo", "1.0.0", eng.storage, trusted_keys=ts) == 1

    # Flag -> Quarantine blocks future installation strictly
    hub.flag_pack("hub.demo", "1.0.0", reporter="user-2", reason="suspected_data_drift")
    assert hub.get_listing("hub.demo", "1.0.0").status == HubListingStatus.FLAGGED
    hub.quarantine_pack("hub.demo", "1.0.0", moderator="sec-lead", reason="investigating")
    with pytest.raises(ValueError, match="quarantined"):
        hub.install_verified("hub.demo", "1.0.0", eng.storage, trusted_keys=ts)


def test_compliance_evidence_exporter_with_non_certifying_disclaimer(tmp_path):
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50), "y": rng.integers(0, 2, 50)})
    rep = veripattern.analyze(df, target="y", domain="credit_audit", registry_db=":memory:", experiment_name="exp-audit")
    pat = PatternDefinition(
        pattern_id="P-COMP-EX",
        name="Credit Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        evidence={"known_limitations": ["Observed only on cohort A"]},
    )
    bundle = export_compliance_evidence_bundle(
        system_name="CreditRisk-Validator",
        patterns=[pat],
        leakage_report=rep.leakage_report,
        pii_redacted=True,
    )
    assert "NON-CERTIFYING" in bundle.disclaimer
    md_path = tmp_path / "evidence.md"
    json_path = tmp_path / "evidence.json"
    md_text = bundle.to_markdown(md_path)
    json_text = bundle.to_json(json_path)
    assert "EU AI Act Art. 10" in md_text
    assert json.loads(json_text)["summary_stats"]["total_controls"] == 5
