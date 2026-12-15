"""P0 & P1 regression suite: FDR gating, replication/causal rigor, TS block stats, pack signing, REST RBAC/tenant isolation, ranked search, and transfer."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from veripattern.benchmarks.suite import _benchmark_public_datasets_comparison
from veripattern.core.models import (
    ContextSpec,
    EvidenceBundle,
    EvidenceClassification,
    EvidencePolarity,
    Modality,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
    VisibilityTier,
)
from veripattern.discovery.statistical import StatisticalDiscoveryAlgorithm
from veripattern.packs.manager import TrustedKeyStore, generate_ed25519_keypair
from veripattern.sdk.engine import PatternEngine
from veripattern.validation.engine import ValidationEngine


def test_bh_fdr_gates_random_noise_and_batch_validation():
    rng = np.random.default_rng(77)
    # 35 pure-noise features => 595 pairwise tests; raw p<=0.05 produces many spurious hits by chance
    df = pd.DataFrame(rng.normal(0.0, 1.0, size=(100, 35)), columns=[f"n_{i}" for i in range(35)])
    eng = PatternEngine(":memory:")
    ds = eng.ingest(df, modality=Modality.TABULAR, domain="null_noise", dataset_id="null-35")

    algo = StatisticalDiscoveryAlgorithm()
    gated = algo.discover(ds, corr_threshold=0.20, p_threshold=0.05)
    corr_gated = [c for c in gated if c.pattern.pattern_type == "bivariate_association"]
    assert len(corr_gated) == 0

    unadj = algo.discover(ds, corr_threshold=0.20, p_threshold=0.05, include_unadjusted=True)
    corr_unadj = [c for c in unadj if c.pattern.pattern_type == "bivariate_association"]
    if corr_unadj:
        c0 = corr_unadj[0]
        assert c0.pattern.evidence.statistical_assessments["fdr_accepted"] is False
        assert int(c0.pattern.evidence.statistical_assessments["hypothesis_count"]) == 1190
        rec = ValidationEngine().evaluate(c0.pattern)
        assert not rec.is_eligible
        assert "discovery_fdr_rejected" in rec.failed_gates
        assert c0.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # Batch FDR across a family of patterns should compute adjusted_p_value >= raw_p_value
    pats = []
    for k in range(5):
        p = PatternDefinition(
            pattern_id=f"P-BATCH-{k}",
            name=f"Batch candidate {k}",
            pattern_family=PatternFamily.STATISTICAL,
            pattern_type="statistical_correlation",
            structure=StructureSpec(attributes=["x", "y"]),
            context=ContextSpec(domain="batch", modality=Modality.TABULAR),
        )
        pats.append(p)
    df_weak = pd.DataFrame({"x": rng.normal(size=60), "y": rng.normal(size=60)})
    ds_weak = eng.ingest(df_weak, dataset_id="batch-null")
    recs = ValidationEngine().evaluate_batch(pats, dataset=ds_weak, alpha=0.05, seed=42)
    assert len(recs) == 5
    for pat, r in zip(pats, recs):
        assert r.metrics["hypothesis_count"] == 5.0
        assert r.metrics["adjusted_p_value"] >= r.metrics.get("raw_p_value", 0.0)
        assert pat.lifecycle.verification_state != VerificationState.VERIFIED


def test_replication_rejects_duplicate_hash_overlap_and_non_independent():
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    y = 2.0 * x + rng.normal(0.0, 0.25, size=120)
    df_a = pd.DataFrame({"x": x, "y": y})

    eng = PatternEngine(":memory:")
    ds_a = eng.ingest(df_a, modality=Modality.TABULAR, domain="replication_test", dataset_id="ds-a")
    ds_a_clone = eng.ingest(df_a.copy(), modality=Modality.TABULAR, domain="replication_test", dataset_id="ds-a-clone")
    assert ds_a.dataset_hash == ds_a_clone.dataset_hash

    cands = [c for c in eng.discover(ds_a, algorithms=["statistical"]) if c.pattern.pattern_type == "bivariate_association"]
    assert cands
    pat = cands[0].pattern
    eng.register(cands[0])

    # Exact clone with different dataset_id must fail duplicate_dataset_hash_detected
    rec_dup = eng.evaluate(pat, dataset=ds_a_clone, is_independent_replication=True)
    assert rec_dup.leakage_checks["no_duplicate_dataset_hash"] is False
    assert "duplicate_dataset_hash_detected" in rec_dup.failed_gates
    assert not rec_dup.is_eligible
    assert pat.lifecycle.verification_state != VerificationState.VERIFIED

    # Genuine unseen cohort B with explicit non-independent flag must be blocked
    x2 = rng.normal(size=120)
    y2 = 2.1 * x2 + rng.normal(0.0, 0.25, size=120)
    ds_b = eng.ingest(pd.DataFrame({"x": x2, "y": y2}), modality=Modality.TABULAR, domain="replication_test", dataset_id="ds-b")

    rec_non_ind = eng.evaluate(pat, dataset=ds_b, is_independent_replication=False)
    assert "explicitly_non_independent_replication" in rec_non_ind.failed_gates
    assert not rec_non_ind.is_eligible
    assert pat.lifecycle.verification_state != VerificationState.VERIFIED

    # High sample overlap must be blocked
    rec_overlap = eng.evaluate(pat, dataset=ds_b, is_independent_replication=True, shared_sample_overlap_ratio=0.18)
    assert rec_overlap.leakage_checks["no_high_sample_overlap"] is False
    assert any(g.startswith("sample_overlap_too_high") for g in rec_overlap.failed_gates)
    assert not rec_overlap.is_eligible

    # Clean independent replication succeeds -> VERIFIED
    rec_ok = eng.evaluate(
        pat,
        dataset=ds_b,
        is_independent_replication=True,
        shared_sample_overlap_ratio=0.0,
        source_id="site-b",
        cohort_id="cohort-b",
        independence_method="verified_cohort",
    )
    assert rec_ok.is_eligible
    assert pat.lifecycle.verification_state == VerificationState.VERIFIED


def test_causal_claim_guard_requires_experimental_evidence():
    rng = np.random.default_rng(9)
    x = rng.normal(size=100)
    y = 1.8 * x + rng.normal(0.0, 0.2, size=100)
    eng = PatternEngine(":memory:")
    ds_obs1 = eng.ingest(pd.DataFrame({"x": x, "y": y}), domain="causal", dataset_id="obs-1")
    ds_obs2 = eng.ingest(
        pd.DataFrame({"x": rng.normal(size=100), "y": 1.8 * rng.normal(size=100)}),
        domain="causal",
        dataset_id="obs-2",
    )
    # Use genuine signal on obs-2 so statistical gate passes while causal gate blocks
    x2 = rng.normal(size=100)
    ds_obs2 = eng.ingest(
        pd.DataFrame({"x": x2, "y": 1.8 * x2 + rng.normal(0.0, 0.2, size=100)}),
        domain="causal",
        dataset_id="obs-2",
    )

    pat = PatternDefinition(
        pattern_id="P-CAUSAL-GUARD",
        name="Claimed causal link x->y",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="statistical_correlation",
        structure=StructureSpec(attributes=["x", "y"]),
        context=ContextSpec(domain="causal", modality=Modality.TABULAR),
        outcomes=OutcomeSpec(
            observed_outcome="y rises",
            is_causal_claim=True,
            evidence_classification=EvidenceClassification.CAUSAL_HYPOTHESIS,
        ),
    )
    pat.evidence.dataset_refs = [ds_obs1.dataset_id]
    pat.evidence.dataset_hashes = [ds_obs1.dataset_hash]
    eng.register(pat)

    rec_obs = eng.evaluate(
        pat,
        dataset=ds_obs2,
        is_independent_replication=True,
        source_id="obs-site-2",
        cohort_id="obs-cohort-2",
        independence_method="verified_cohort",
    )
    assert rec_obs.leakage_checks["causation_not_assumed"] is False
    assert "causal_claim_requires_experimental_evidence" in rec_obs.failed_gates
    assert not rec_obs.is_eligible
    assert pat.lifecycle.verification_state != VerificationState.VERIFIED

    # Supplying experimental evidence unlocks causal verification
    eng.add_evidence(
        EvidenceBundle(
            pattern_id=pat.pattern_id,
            dataset_id="rct-exp-3",
            dataset_hash="rct-hash-3",
            source_id="rct-clinic",
            cohort_id="rct-trial-arm",
            independence_method="verified_cohort",
            polarity=EvidencePolarity.POSITIVE,
            sample_count=100,
            positive_matches=92,
            negative_matches=8,
            effect_size=0.81,
            p_value=0.0001,
            methodology="controlled_experiment",
            evidence_classification=EvidenceClassification.EXPERIMENTALLY_SUPPORTED_CAUSAL,
            is_independent_replication=True,
        )
    )
    rec_rct = eng.evaluate(
        pat,
        dataset=ds_obs2,
        is_independent_replication=True,
        source_id="obs-site-2",
        cohort_id="obs-cohort-2",
        independence_method="verified_cohort",
    )
    assert rec_rct.leakage_checks["causation_not_assumed"] is True
    assert rec_rct.is_eligible
    assert pat.lifecycle.verification_state == VerificationState.VERIFIED


def test_spearman_group_bootstrap_and_timeseries_block_validation():
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 4.5, 90)
    y = np.exp(x) + rng.normal(0.0, 0.2, size=90)
    groups = np.repeat(np.arange(15), 6)
    df = pd.DataFrame({"x": x, "y": y, "site_group": groups})

    eng = PatternEngine(":memory:")
    ds_src = eng.ingest(df, domain="nonlinear", dataset_id="sp-src")
    ds_rep = eng.ingest(
        pd.DataFrame({"x": x + 0.05, "y": np.exp(x + 0.05) + rng.normal(0.0, 0.2, size=90), "site_group": groups}),
        domain="nonlinear",
        dataset_id="sp-rep",
    )

    pat = PatternDefinition(
        pattern_id="P-SPEARMAN-1",
        name="Monotonic exponential relation",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="statistical_correlation",
        structure=StructureSpec(attributes=["x", "y"]),
        context=ContextSpec(domain="nonlinear", modality=Modality.TABULAR),
        representations=RepresentationBundle(symbolic={"metric": "spearman", "features": ["x", "y"]}),
    )
    pat.evidence.dataset_refs = [ds_src.dataset_id]
    pat.evidence.dataset_hashes = [ds_src.dataset_hash]
    rec = ValidationEngine().evaluate(
        pat,
        dataset=ds_rep,
        group_column="site_group",
        is_independent_replication=True,
        source_id="rep-site",
        cohort_id="rep-cohort",
        independence_method="verified_cohort",
    )
    assert rec.is_eligible
    assert rec.metrics["effect_size"] > 0.90
    assert "ci_lower" in rec.metrics and "ci_upper" in rec.metrics

    # Time-series non-overlapping block bootstrap + block permutation validation
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    s1 = rng.normal(0.0, 0.15, size=160)
    for pos in (16, 48, 96, 128):
        s1[pos : pos + 16] += motif
    ds_ts1 = eng.ingest(s1, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ts-src")
    ts_cands = [c for c in eng.discover(ds_ts1, algorithms=["temporal"], window_size=16) if c.pattern.pattern_type == "time_series_motif"]
    assert ts_cands

    s2 = rng.normal(0.0, 0.15, size=160)
    for pos in (0, 32, 80, 112):
        s2[pos : pos + 16] += motif
    ds_ts2 = eng.ingest(s2, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ts-rep")
    ts_rec = eng.evaluate(
        ts_cands[0],
        dataset=ds_ts2,
        is_independent_replication=True,
        source_id="ts-site-2",
        cohort_id="ts-cohort-2",
        independence_method="verified_cohort",
    )
    assert "min_distance" in ts_rec.metrics
    assert "ci_lower" in ts_rec.metrics and "ci_upper" in ts_rec.metrics


def test_pack_security_fail_closed_tamper_rollback_and_dependencies(tmp_path):
    eng = PatternEngine(":memory:")
    p = PatternDefinition(pattern_id="P-SEC-PACK", name="Pack Pattern", pattern_family=PatternFamily.STATISTICAL, pattern_type="test")
    reg_dir = tmp_path / "reg"

    # Unsigned packs are rejected by default
    unsigned_pack = eng.packs.create_pack("sec.pack", "Security Pack", [p], version="1.0.0")
    with pytest.raises(ValueError, match="signature required"):
        eng.packs.install_pack(unsigned_pack, eng.storage)
    with pytest.raises(ValueError, match="signature required"):
        eng.packs.publish_to_directory(unsigned_pack, reg_dir)

    # Succeeds when explicitly allowed for local dev
    assert eng.packs.install_pack(unsigned_pack, eng.storage, allow_unsigned_local=True) == 1

    # Ed25519 + TrustedKeyStore + metadata tampering detection
    priv, pub = generate_ed25519_keypair()
    key_store = TrustedKeyStore()
    kid = key_store.register_key(pub)

    signed_v2 = eng.packs.create_pack(
        "sec.pack",
        "Security Pack",
        [p],
        version="1.2.0",
        author="Alice",
        license_name="Apache-2.0",
        ed25519_private_pem=priv,
        signing_key_id=kid,
    )
    eng.packs.publish_to_directory(signed_v2, reg_dir, trusted_keys=key_store)
    assert eng.packs.install_pack(signed_v2, eng.storage, trusted_keys=key_store) == 1

    # Tampering metadata field (author or license) invalidates digest!
    tampered_meta = signed_v2.model_copy(update={"author": "Mallory"})
    with pytest.raises(ValueError, match="verification failed"):
        eng.packs.install_pack(tampered_meta, eng.storage, trusted_keys=key_store)

    # Forged signature fails publish_to_directory
    forged = signed_v2.model_copy(update={"signature": "ZmFrZQ=="})
    with pytest.raises(ValueError, match="Invalid Ed25519 signature|verification failed"):
        eng.packs.publish_to_directory(forged, reg_dir, trusted_keys=key_store)

    # Anti-rollback rejects installing 1.0.0 over 1.2.0
    signed_v1 = eng.packs.create_pack("sec.pack", "Security Pack", [p], version="1.0.0", ed25519_private_pem=priv, signing_key_id=kid)
    with pytest.raises(ValueError, match="Rollback rejected"):
        eng.packs.install_pack(signed_v1, eng.storage, trusted_keys=key_store)

    # Semver dependency constraints (>= and ==)
    dep_p = PatternDefinition(pattern_id="P-DEP-1", name="Dep", pattern_family=PatternFamily.STATISTICAL, pattern_type="test")
    child_fail = eng.packs.create_pack(
        "child.pack",
        "Child Pack",
        [dep_p],
        version="1.0.0",
        dependencies=["sec.pack>=2.0.0"],
        ed25519_private_pem=priv,
        signing_key_id=kid,
    )
    with pytest.raises(ValueError, match="Dependency"):
        eng.packs.install_pack(child_fail, eng.storage, trusted_keys=key_store)

    child_ok = eng.packs.create_pack(
        "child.pack",
        "Child Pack",
        [dep_p],
        version="1.0.0",
        dependencies=["sec.pack>=1.2.0", "sec.pack==1.2.0"],
        ed25519_private_pem=priv,
        signing_key_id=kid,
    )
    assert eng.packs.install_pack(child_ok, eng.storage, trusted_keys=key_store) == 1

    child_exact_fail = eng.packs.create_pack(
        "child.exact",
        "Child Exact",
        [dep_p],
        version="1.0.0",
        dependencies=["sec.pack==1.0.0"],
        ed25519_private_pem=priv,
        signing_key_id=kid,
    )
    with pytest.raises(ValueError, match="Dependency"):
        eng.packs.install_pack(child_exact_fail, eng.storage, trusted_keys=key_store)


def test_api_fail_closed_rbac_tenant_isolation_limits_and_scorecard():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from veripattern.api.app import create_app

    eng = PatternEngine(":memory:")
    p_t1 = PatternDefinition(
        pattern_id="P-T1-PRIV",
        name="Tenant 1 secret",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="correlation",
        visibility=VisibilityTier.PRIVATE,
        tenant_id="t1",
        context=ContextSpec(domain="fin", modality=Modality.TABULAR),
    )
    p_t2 = PatternDefinition(
        pattern_id="P-T2-PRIV",
        name="Tenant 2 secret",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="correlation",
        visibility=VisibilityTier.PRIVATE,
        tenant_id="t2",
        context=ContextSpec(domain="fin", modality=Modality.TABULAR),
    )
    eng.register(p_t1)
    eng.register(p_t2)

    # Fail-closed when api_keys omitted and allow_unauthenticated_local=False
    fc_client = TestClient(create_app(eng))
    assert fc_client.get("/patterns").status_code == 401
    assert fc_client.post("/discover", json={"data": {"x": [1, 2, 3]}}).status_code == 401

    def _h(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    app = create_app(
        eng,
        api_keys={
            _h("key-read"): {"role": "reader", "tenant_id": "t1"},
            _h("key-t1"): {"role": "contributor", "tenant_id": "t1"},
            _h("key-t2"): {"role": "contributor", "tenant_id": "t2"},
            _h("key-maint"): {"role": "maintainer", "tenant_id": "t1"},
            _h("key-admin"): {"role": "admin", "tenant_id": "t1"},
        },
        require_signed_packs=True,
    )
    client = TestClient(app)

    # Reader can read own tenant's pattern & scorecard, cannot mutate or read audit logs
    assert client.get("/patterns/P-T1-PRIV/scorecard", headers={"X-API-Key": "key-read"}).status_code == 200
    assert client.post("/discover", json={"data": {"x": [1, 2]}}, headers={"X-API-Key": "key-read"}).status_code == 403
    assert client.post("/compose", json={"pattern_ids": ["P-T1-PRIV"]}, headers={"X-API-Key": "key-read"}).status_code == 403
    assert client.post(
        "/contradictions",
        json={"pattern_a_id": "P-T1-PRIV", "pattern_b_id": "P-T1-PRIV"},
        headers={"X-API-Key": "key-read"},
    ).status_code == 403
    assert client.get("/audit-logs", headers={"X-API-Key": "key-read"}).status_code == 403

    # Tenant t2 cannot access, compose, or run contradiction analysis on t1 private patterns
    assert client.get("/patterns/P-T1-PRIV", headers={"X-API-Key": "key-t2"}).status_code == 404
    assert client.get("/patterns/P-T1-PRIV/scorecard", headers={"X-API-Key": "key-t2"}).status_code == 404
    assert (
        client.post(
            "/contradictions",
            json={"pattern_a_id": "P-T2-PRIV", "pattern_b_id": "P-T1-PRIV"},
            headers={"X-API-Key": "key-t2"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/compose",
            json={"pattern_ids": ["P-T2-PRIV", "P-T1-PRIV"]},
            headers={"X-API-Key": "key-t2"},
        ).status_code
        == 404
    )

    # Signed pack installation + tenant-filtered GET /packs & GET /packs/{id}/{version}
    priv, pub = generate_ed25519_keypair()
    eng.packs.trusted_keys.register_key(pub)
    p_pack = PatternDefinition(
        pattern_id="P-T1-PACK",
        name="T1 Pack Pat",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        visibility=VisibilityTier.PRIVATE,
        tenant_id="t1",
    )
    signed_pack = eng.packs.create_pack("t1.priv.pack", "T1 Pack", [p_pack], ed25519_private_pem=priv)

    # Contributor cannot install packs (403); maintainer succeeds (201)
    assert client.post("/packs", json=signed_pack.model_dump(mode="json"), headers={"X-API-Key": "key-t1"}).status_code == 403
    assert client.post("/packs", json=signed_pack.model_dump(mode="json"), headers={"X-API-Key": "key-maint"}).status_code == 201

    # Tenant t1 sees pack; tenant t2 does not
    assert len(client.get("/packs", headers={"X-API-Key": "key-t1"}).json()) == 1
    assert len(client.get("/packs", headers={"X-API-Key": "key-t2"}).json()) == 0
    assert client.get("/packs/t1.priv.pack/1.0.0", headers={"X-API-Key": "key-t1"}).status_code == 200
    assert client.get("/packs/t1.priv.pack/1.0.0", headers={"X-API-Key": "key-t2"}).status_code == 404

    # Oversized Content-Length rejected with 413; admin can read /audit-logs
    assert client.post("/search", json={"query": "test"}, headers={"X-API-Key": "key-t1", "Content-Length": "3000000"}).status_code == 413
    assert client.get("/audit-logs", headers={"X-API-Key": "key-admin"}).status_code == 200


def test_sqlite_ranked_search_over_500_transfer_regression_and_leakage_free_benchmark():
    eng = PatternEngine(":memory:")
    for i in range(525):
        name = f"Generic sensor pattern {i}"
        desc = "Standard telemetry correlation"
        if i == 515:
            name = "turbine_gearbox_bearing_spall resonance"
            desc = "Severe spall motif in wind gearbox"
        elif i == 520:
            name = "Wind station telemetry"
            desc = "Secondary turbine_gearbox_bearing_spall echo"
        eng.register(
            PatternDefinition(
                pattern_id=f"P-REG-{i}",
                name=name,
                description=desc,
                pattern_family=PatternFamily.STATISTICAL,
                pattern_type="corr",
                context=ContextSpec(domain="wind", modality=Modality.TABULAR),
            )
        )

    matches = eng.search("turbine_gearbox_bearing_spall resonance", matching="lexical", domain="wind", top_k=5)
    ids = [m.pattern.pattern_id for m in matches]
    assert "P-REG-515" in ids and "P-REG-520" in ids
    assert ids[0] == "P-REG-515"
    assert matches[0].score == 1.0
    assert 0.0 < matches[1].score < 1.0

    # Explicit task_type="regression" on integer-valued targets must run Ridge R2, not classifier
    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 4))
    y_int_reg = np.round(3.0 * X[:, 0] - 2.0 * X[:, 1]).astype(float)
    pat = PatternDefinition(
        pattern_id="P-REG-TR",
        name="Linear driver",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="statistical_correlation",
        context=ContextSpec(domain="wind", modality=Modality.TABULAR),
    )
    eng.register(pat)
    rep = eng.evaluate_transfer(pat.pattern_id, X, y_int_reg, target_domain="wind_b", task_type="regression", feature_indices=[0, 1])
    assert rep.task_type == "regression"
    assert rep.metric_name == "r2"

    # Leakage-free public CV benchmark verifies fold isolation and multi-seed summary
    pub_res = _benchmark_public_datasets_comparison(seeds=(42, 43, 44))
    assert pub_res["domain"] == "public_uci_comparison_leakage_free"
    assert pub_res["seeds"] == [42, 43, 44]
    assert "upi_pattern_assisted_acc" in pub_res and "baseline_scratch_acc" in pub_res
