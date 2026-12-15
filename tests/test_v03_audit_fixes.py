"""Regression tests for second audit P0/P1 findings: row-overlap detection, Fisher p-aggregation, fold-isolated transfer, DNA coverage, and API isolation."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from veripattern.core.models import (
    ContextSpec,
    EvaluationRequest,
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    PatternDefinition,
    PatternFamily,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
    VisibilityTier,
)
from veripattern.dna.engine import PatternDNAEngine
from veripattern.packs.manager import generate_ed25519_keypair
from veripattern.sdk.engine import PatternEngine
from veripattern.transfer.engine import TransferabilityEngine


def test_row_overlap_detected_even_when_dataset_hashes_differ():
    rng = np.random.default_rng(101)
    x = rng.normal(size=100)
    y = 2.5 * x + rng.normal(0.0, 0.2, size=100)
    df_a = pd.DataFrame({"x": x, "y": y})

    # Share 85 exact rows + modify 15 rows => hashes differ, yet sample overlap is 85%!
    df_b = df_a.copy()
    df_b.iloc[85:, :] = df_b.iloc[85:, :] + 0.5

    eng = PatternEngine(":memory:")
    ds_a = eng.ingest(df_a, domain="overlap", dataset_id="ds-a", source_id="sensor-1")
    ds_b = eng.ingest(df_b, domain="overlap", dataset_id="ds-b", source_id="sensor-1-edited")
    assert ds_a.dataset_hash != ds_b.dataset_hash

    cands = eng.discover(ds_a, algorithms=["statistical"])
    assoc = next(c for c in cands if c.pattern.pattern_type == "bivariate_association")
    eng.register(assoc)

    rec = eng.evaluate(
        assoc,
        dataset=ds_b,
        request=EvaluationRequest(
            is_independent_replication=True,
            source_id="sensor-1-edited",
            cohort_id="cohort-b",
        ),
    )
    assert rec.metrics["sample_overlap_ratio"] >= 0.80
    assert rec.leakage_checks["no_high_sample_overlap"] is False
    assert rec.replication_status == "OVERLAPPING"
    assert not rec.is_eligible
    assert assoc.pattern.lifecycle.verification_state != VerificationState.VERIFIED


def test_fisher_aggregation_and_honest_correction_labeling():
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-FISH-1",
        name="Multi-cohort rule",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["x", "y"]),
    )
    eng.register(pat)
    # One fluke p=0.001 and two null replications p=0.90 => Fisher combine must NOT use min=0.001
    eng.add_evidence(
        EvidenceBundle(
            pattern_id=pat.pattern_id,
            polarity=EvidencePolarity.POSITIVE,
            dataset_id="ds-1",
            dataset_hash="h1",
            sample_count=50,
            positive_matches=40,
            effect_size=0.45,
            p_value=0.001,
            is_independent_replication=True,
        )
    )
    for idx in (2, 3):
        eng.add_evidence(
            EvidenceBundle(
                pattern_id=pat.pattern_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=f"ds-{idx}",
                dataset_hash=f"h{idx}",
                sample_count=50,
                positive_matches=25,
                effect_size=0.05,
                p_value=0.90,
                is_independent_replication=True,
            )
        )
    rec = eng.evaluate(pat, hypothesis_count=10, correction_method="benjamini_hochberg")
    assert rec.metrics["raw_p_value"] > 0.005
    assert "inconsistent_replication_evidence" in rec.failed_gates
    assert rec.reproducibility_config["correction_applied"] == "bonferroni_single_hypothesis_bound"

    # Passing family_p_values performs genuine BH adjustment
    rec_bh = eng.evaluate(
        pat,
        correction_method="benjamini_hochberg",
        family_p_values=[0.0001, 0.0002, 0.5, 0.8],
    )
    assert rec_bh.reproducibility_config["correction_applied"] == "benjamini_hochberg"


def test_transfer_inconclusive_verdict_inside_fold_transformer_and_purged_walk_forward():
    rng = np.random.default_rng(7)
    # Stateful transformer recording exact fit sizes to prove zero full-dataset leakage
    seen_fit_sizes: list[int] = []

    class TrackingFoldTransformer:
        def fit(self, X, y=None):
            seen_fit_sizes.append(len(X))
            self.mean_ = np.mean(X, axis=0)
            return self

        def transform(self, X):
            return np.mean((X - self.mean_) ** 2, axis=1, keepdims=True)

        def fit_transform(self, X, y=None):
            return self.fit(X, y).transform(X)

    X = rng.normal(size=(90, 5))
    y = (X[:, 0] > 0).astype(int)
    pat = PatternDefinition(
        pattern_id="P-TR-GATE",
        name="Transfer Gate Test",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        context=ContextSpec(domain="fin", modality=Modality.TABULAR),
    )

    tr_engine = TransferabilityEngine()
    rep_inc = tr_engine.evaluate_transfer(
        pat,
        X,
        y,
        cv_strategy="purged_walk_forward",
        eval_metric="balanced_accuracy",
        pattern_feature_transformer=TrackingFoldTransformer(),
        purge_samples=4,
        embargo_samples=2,
        n_splits=4,
        seed=7,
    )
    # Every fold fit call received strictly a training prefix (< total 90), never full dataset
    assert len(seen_fit_sizes) == 4
    assert all(sz < len(X) - 5 for sz in seen_fit_sizes)
    assert rep_inc.cv_strategy == "purged_walk_forward"
    assert rep_inc.metric_name == "balanced_accuracy"
    assert rep_inc.fold_isolation_enforced is True
    # Noisy pattern signal on linear problem must NOT be falsely classified positive_transfer
    assert rep_inc.verdict in ("neutral", "inconclusive")


def test_dna_coverage_uncertainty_and_calibration():
    dna_eng = PatternDNAEngine()
    sparse_a = PatternDefinition(
        pattern_id="SP-A",
        name="Sparse A",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="",
        context=ContextSpec(domain="alpha", modality=Modality.TABULAR),
    )
    sparse_b = PatternDefinition(
        pattern_id="SP-B",
        name="Sparse B",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="",
        context=ContextSpec(domain="alpha", modality=Modality.TABULAR),
    )
    cmp_sparse = dna_eng.compare(dna_eng.generate(sparse_a), dna_eng.generate(sparse_b), min_coverage=0.5)
    # Only context & modality are present out of 8 dims => coverage 0.25 < 0.5 => high uncertainty + penalized score
    assert cmp_sparse.dimension_coverage == 0.25
    assert cmp_sparse.min_coverage_met is False
    assert cmp_sparse.uncertainty == "high"
    assert (cmp_sparse.composite_score or 0.0) < 1.0

    # Calibration benchmark discriminates same vs unrelated
    rich_a = PatternDefinition(
        pattern_id="RICH-A",
        name="Rich A",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        structure=StructureSpec(attributes=["x", "y"], constraints=["r>0.7"]),
        context=ContextSpec(domain="alpha", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"r": 0.9}, semantic={"concepts": ["load", "latency"]}),
        tags=["load"],
    )
    rich_unrelated = PatternDefinition(
        pattern_id="RICH-C",
        name="Different",
        pattern_family=PatternFamily.STRUCTURAL,
        pattern_type="graph",
        structure=StructureSpec(attributes=["u", "v"]),
        context=ContextSpec(domain="bio", modality=Modality.GRAPH),
        representations=RepresentationBundle(numerical_features={"r": -0.9}, semantic={"concepts": ["protein"]}),
        tags=["bio"],
    )
    cal = dna_eng.benchmark_calibration(
        [
            (rich_a, rich_a.model_copy(), "same"),
            (rich_a, rich_unrelated, "unrelated"),
        ]
    )
    assert cal["calibration_accuracy"] == 1.0


def test_api_v1_replication_preranking_tenant_filter_streamed_size_and_trusted_keys():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from veripattern.api.app import create_app

    eng = PatternEngine(":memory:")
    # Register 12 tenant-1 private patterns matching 'canary_token', plus 1 public pattern matching 'canary_token'
    for i in range(12):
        eng.register(
            PatternDefinition(
                pattern_id=f"P-T1-{i}",
                name=f"canary_token secret {i}",
                pattern_family=PatternFamily.STATISTICAL,
                pattern_type="corr",
                visibility=VisibilityTier.PRIVATE,
                tenant_id="t1",
                context=ContextSpec(domain="sec", modality=Modality.TABULAR),
            )
        )
    eng.register(
        PatternDefinition(
            pattern_id="P-PUB-CANARY",
            name="Public telemetry pattern",
            description="Contains canary_token in public description",
            pattern_family=PatternFamily.STATISTICAL,
            pattern_type="corr",
            visibility=VisibilityTier.PUBLIC,
            tenant_id="t1",
            context=ContextSpec(domain="sec", modality=Modality.TABULAR),
        )
    )

    priv_pem, pub_pem = generate_ed25519_keypair()

    def _h(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    app = create_app(
        eng,
        api_keys={
            _h("k-t2"): {"role": "contributor", "tenant_id": "t2"},
            _h("k-maint"): {"role": "maintainer", "tenant_id": "t2"},
        },
        trusted_key_pems=[pub_pem],
        max_request_bytes=4096,
    )
    client = TestClient(app)

    # SQL pre-filter must exclude t1's 12 private matches BEFORE top_k=3 slicing so t2 still gets P-PUB-CANARY!
    res = client.post(
        "/search",
        headers={"X-API-Key": "k-t2"},
        json={"query": "canary_token", "matching": "lexical", "domain": "sec", "top_k": 3},
    )
    assert res.status_code == 200
    found_ids = [m["pattern"]["pattern_id"] for m in res.json()]
    assert "P-PUB-CANARY" in found_ids

    # Submit /v1 replication & check /v1/patterns/{id}/applicability + /evidence
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    ds_pub = pd.DataFrame({"x": x, "y": 2.0 * x})
    disc = client.post(
        "/discover",
        headers={"X-API-Key": "k-t2"},
        json={"data": ds_pub.to_dict(orient="list"), "modality": "tabular", "domain": "sec", "source_id": "lab-1"},
    )
    assert disc.status_code == 200
    pid = next(p["pattern_id"] for p in disc.json()["patterns"] if p["pattern_type"] == "bivariate_association")

    x2 = rng.normal(size=50)
    rep_res = client.post(
        f"/v1/patterns/{pid}/replications",
        headers={"X-API-Key": "k-t2"},
        json={
            "replication": {
                "dataset_id": "lab-2-ds",
                "source_id": "lab-2",
                "cohort_id": "c-2",
                "independence_method": "verified_cohort",
                "is_independent_replication": True,
            },
            "data": {"x": x2.tolist(), "y": (2.0 * x2).tolist()},
            "modality": "tabular",
            "domain": "sec",
        },
    )
    assert rep_res.status_code == 201
    assert rep_res.json()["replication_status"] == "INDEPENDENCE_VERIFIED"
    assert client.get(f"/v1/patterns/{pid}/scorecard", headers={"X-API-Key": "k-t2"}).json()["verification_state"] == "verified"

    app_check = client.post(
        f"/v1/patterns/{pid}/applicability",
        headers={"X-API-Key": "k-t2"},
        json={"domain": "sec", "modality": "tabular", "features": ["x", "y"], "sample_count": 50},
    )
    assert app_check.status_code == 200
    assert app_check.json()["applicability"]["applicable"] is True
    assert app_check.json()["detector_compatibility"]["compatible"] is True

    # Trusted key configured in create_app verifies signed pack cleanly on POST /packs
    signed_p = PatternDefinition(
        pattern_id="P-T2-PK",
        name="T2 Signed Pack",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        visibility=VisibilityTier.PUBLIC,
    )
    pack = eng.packs.create_pack("t2.pub.pack", "T2 Public Pack", [signed_p], ed25519_private_pem=priv_pem)
    assert client.post("/packs", headers={"X-API-Key": "k-maint"}, json=pack.model_dump(mode="json")).status_code == 201

    # Streamed oversized request body rejected with 413 even without huge explicit Content-Length reliance
    big_payload = '{"query": "' + ("a" * 5000) + '"}'
    oversized = client.post("/search", headers={"X-API-Key": "k-t2", "Content-Type": "application/json"}, content=big_payload)
    assert oversized.status_code == 413
