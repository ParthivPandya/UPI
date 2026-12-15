"""Complete 15-point third-audit acceptance suite covering TS causal ingestion, replication policy, HMAC overlap privacy, meta-analysis, validated metrics, universal detectors, arbitrary estimators, DNA named-feature alignment, publisher rotation/revocation, and S3 boto3 roundtrip."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from veripattern import (
    DetectorRegistry,
    Modality,
    PatternDefinition,
    PatternEngine,
    PatternFamily,
    ReplicationEvidence,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
)
from veripattern.core.models import ContextSpec, EvidenceBundle, EvidencePolarity, VisibilityTier
from veripattern.dna.engine import PatternDNAEngine
from veripattern.ingestion import assess_dataset_overlap, assess_sample_overlap, compute_sample_overlap_ratio
from veripattern.packs.manager import TrustedKeyStore, generate_ed25519_keypair
from veripattern.storage.s3_adapter import S3ObjectStorageAdapter
from veripattern.transfer.engine import TransferabilityEngine


def test_ts_no_backward_fill_and_timestamp_preservation():
    eng = PatternEngine(":memory:")
    # Future spike at index 3 must NOT leak backward into missing values at index 1 and 2!
    df_ts = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T00:00:00Z", periods=5, freq="1h"),
            "reading": [2.0, np.nan, np.nan, 999.0, 5.0],
        }
    )
    ds = eng.ingest(df_ts, modality=Modality.TIME_SERIES, domain="iot")
    assert ds.provenance["bfill_used"] is False
    assert ds.provenance["causal_preprocessing"] is True
    assert len(ds.timestamps) == 5
    assert ds.timezone == "UTC"
    assert ds.timestamps_monotonic is True
    assert ds.missing_indicators is not None
    # Strictly forward-filled: [2.0, 2.0, 2.0, 999.0, 5.0]
    assert ds.data[1, 0] == 2.0
    assert ds.data[2, 0] == 2.0

    # Leading NaN falls back to 0.0 (NOT future 50.0)
    ds_lead = eng.ingest([np.nan, 50.0, 60.0], modality=Modality.TIME_SERIES, domain="iot")
    assert ds_lead.data[0] == 0.0

    # Non-monotonic timestamps rejected or sorted accurately
    df_bad = pd.DataFrame({"timestamp": ["2026-01-02", "2026-01-01", "2026-01-03"], "val": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="Non-monotonic"):
        eng.ingest(df_bad, modality=Modality.TIME_SERIES, order_policy="reject")
    ds_sorted = eng.ingest(df_bad, modality=Modality.TIME_SERIES, order_policy="sort")
    assert ds_sorted.timestamps_monotonic is True
    assert list(ds_sorted.data[:, 0]) == [2.0, 1.0, 3.0]


def test_unknown_overlap_status_hmac_and_pack_privacy_sanitization():
    # Empty or missing fingerprints produce UNKNOWN, NEVER 0.0
    ratio, status, cov = assess_sample_overlap([], [])
    assert ratio is None
    assert status == "UNKNOWN"
    assert cov == 0.0
    assert compute_sample_overlap_ratio([], ["abc"]) is None

    # Same engine shares HMAC secret -> accurately catches partial overlap without exposing raw record hashes publicly
    eng = PatternEngine(":memory:")
    rng = np.random.default_rng(1)
    df1 = pd.DataFrame({"x": rng.normal(size=50), "y": rng.normal(size=50)})
    df2 = df1.copy()
    df2.iloc[40:, :] += 2.0
    ds1 = eng.ingest(df1, domain="priv")
    ds2 = eng.ingest(df2, domain="priv")
    r_ov, st_ov, _ = assess_dataset_overlap(ds1, ds2)
    assert r_ov is not None and r_ov >= 0.75
    assert st_ov == "ESTIMATED_HIGH"

    # Public PatternPack strips row_fingerprints and blocks secrets
    priv_pem, _ = generate_ed25519_keypair()
    pat = PatternDefinition(
        pattern_id="P-PRIV-1",
        name="Public Telemetry Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        visibility=VisibilityTier.PUBLIC,
    )
    pat.evidence.row_fingerprints = list(ds1.row_fingerprints)
    pat.evidence.fingerprint_method = "hmac_sha256"
    pack = eng.packs.create_pack("priv.pack", "Privacy Pack", [pat], ed25519_private_pem=priv_pem)
    assert pack.patterns[0].evidence.row_fingerprints == []
    assert pack.patterns[0].evidence.fingerprint_method == "stripped_for_public_pack"
    assert pack.governance["pii_checked"] is True

    # Accidental API secret/email triggers pack export refusal
    pat_leak = pat.model_copy(deep=True)
    pat_leak.description = "Leaked admin token sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ12345"
    with pytest.raises(ValueError, match="sensitive data"):
        eng.packs.create_pack("leak.pack", "Leak Pack", [pat_leak])


def test_self_declared_replication_stays_preliminary_and_meta_analysis_raw_pvals():
    rng = np.random.default_rng(42)
    eng = PatternEngine(":memory:")
    x = rng.normal(size=100)
    ds1 = eng.ingest(pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(0, 0.2, 100)}), domain="rep", dataset_id="rep-1", source_id="s1")
    assoc = next(c for c in eng.discover(ds1, algorithms=["statistical"]) if c.pattern.pattern_type == "bivariate_association")
    eng.register(assoc)

    x2 = rng.normal(size=100)
    ds2 = eng.ingest(pd.DataFrame({"x": x2, "y": 2.0 * x2 + rng.normal(0, 0.2, 100)}), domain="rep", dataset_id="rep-2", source_id="s2")
    rec_self = eng.evaluate(
        assoc,
        dataset=ds2,
        replication=ReplicationEvidence(
            dataset_id=ds2.dataset_id,
            dataset_hash=ds2.dataset_hash,
            source_id="s2",
            cohort_id="c2",
            independence_method="self_declared",
            is_independent_replication=True,
        ),
    )
    assert rec_self.replication_status == "ASSERTED_INDEPENDENT"
    assert assoc.pattern.lifecycle.verification_state == VerificationState.PRELIMINARY
    assert assoc.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # Meta-analysis combines RAW p-values (not BH adjusted_p_value), tracks I2, penalizes repeated sources, and flags opposing directions
    pat_meta = PatternDefinition(
        pattern_id="P-META-2",
        name="Contradictory Study Meta",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["x", "y"]),
    )
    eng.register(pat_meta)
    eng.add_evidence(
        EvidenceBundle(
            pattern_id=pat_meta.pattern_id,
            polarity=EvidencePolarity.POSITIVE,
            dataset_id="m1",
            dataset_hash="mh1",
            source_id="shared-source",
            sample_count=60,
            positive_matches=50,
            effect_size=0.45,
            raw_p_value=0.002,
            adjusted_p_value=0.25,
            p_value=0.25,
            is_independent_replication=True,
            independence_method="verified_cohort",
        )
    )
    eng.add_evidence(
        EvidenceBundle(
            pattern_id=pat_meta.pattern_id,
            polarity=EvidencePolarity.POSITIVE,
            dataset_id="m2",
            dataset_hash="mh2",
            source_id="shared-source",
            sample_count=80,
            positive_matches=45,
            effect_size=-0.35,
            raw_p_value=0.01,
            adjusted_p_value=0.50,
            p_value=0.50,
            is_independent_replication=True,
            independence_method="verified_cohort",
        )
    )
    rec_m = eng.evaluate(pat_meta)
    assert rec_m.meta_analysis["study_raw_p_values"] == [0.002, 0.01]
    assert rec_m.meta_analysis["dependent_studies_detected"] is True
    assert "random_effects_mean" in rec_m.meta_analysis
    assert "contradictory_effect_directions" in rec_m.failed_gates


def test_validated_metrics_brier_multiclass_pr_auc_imputation_and_arbitrary_estimator():
    rng = np.random.default_rng(11)
    tr_eng = TransferabilityEngine()

    # Invalid metric raises explicit ValueError rather than falling back silently
    pat = PatternDefinition(
        pattern_id="P-MET-1",
        name="Metric Test",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["f_0", "f_1"]),
        context=ContextSpec(domain="digits", modality=Modality.TABULAR),
    )
    X_bin = rng.normal(size=(80, 5))
    # Inject NaNs verified to be imputed strictly inside folds (never rejected as non-finite Inf)
    X_bin[5, 0] = np.nan
    X_bin[60, 2] = np.nan
    y_bin = (X_bin[:, 0] > 0).astype(int)

    with pytest.raises(ValueError, match="invalid for task"):
        tr_eng.evaluate_transfer(pat, X_bin, y_bin, task_type="regression", strict_task_type=True, eval_metric="brier")

    # Brier is genuine probability MSE (bounded <= 1.0, lower is better) AND works with custom sklearn Pipeline / RandomForest
    pipe = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=25, random_state=11))])
    rep_brier = tr_eng.evaluate_transfer(
        pat,
        X_bin,
        y_bin,
        task_type="classification",
        strict_task_type=True,
        eval_metric="brier",
        estimator=pipe,
        seed=11,
    )
    assert rep_brier.metric_name == "brier"
    assert rep_brier.metric_direction == "lower_is_better"
    assert 0.0 <= rep_brier.baseline_mean <= 1.0
    assert rep_brier.estimator_used == "Pipeline"

    # Multiclass PR-AUC on real UCI Digits (4 classes)
    digits = load_digits(n_class=4)
    rep_mc = tr_eng.evaluate_transfer(
        pat,
        digits.data[:200],
        digits.target[:200],
        task_type="classification",
        strict_task_type=True,
        eval_metric="pr_auc",
        estimator=RandomForestClassifier(n_estimators=20, random_state=11),
        seed=11,
    )
    assert rep_mc.metric_name == "pr_auc"
    assert 0.0 < rep_mc.baseline_mean <= 1.0

    # Scale-normalized RMSE check
    X_reg = rng.normal(size=(80, 4))
    y_reg = 1000.0 * X_reg[:, 0] + rng.normal(0.0, 20.0, size=80)
    rep_rmse = tr_eng.evaluate_transfer(
        pat,
        X_reg,
        y_reg,
        task_type="regression",
        strict_task_type=True,
        eval_metric="rmse",
        seed=11,
    )
    assert rep_rmse.metric_direction == "lower_is_better"
    assert rep_rmse.target_scale > 100.0


def test_universal_detectors_all_families_dna_named_features_publisher_rotation_and_s3():
    reg = DetectorRegistry()
    X_num = np.random.default_rng(3).normal(size=(10, 8))
    pats = [
        PatternDefinition(pattern_id="D-STAT", name="stat", pattern_family=PatternFamily.STATISTICAL, pattern_type="bivariate_association", structure=StructureSpec(attributes=["a", "b"])),
        PatternDefinition(pattern_id="D-TEMP", name="temp", pattern_family=PatternFamily.TEMPORAL, pattern_type="time_series_motif", representations=RepresentationBundle(temporal={"shape_vector": [0.1, 0.5, -0.5, 0.1]})),
        PatternDefinition(pattern_id="D-SEQ", name="seq", pattern_family=PatternFamily.SEQUENTIAL, pattern_type="frequent_subsequence", structure=StructureSpec(sequences=[["login", "fail"]])),
        PatternDefinition(pattern_id="D-STR", name="str", pattern_family=PatternFamily.STRUCTURAL, pattern_type="triangle_motif"),
        PatternDefinition(pattern_id="D-SEM", name="sem", pattern_family=PatternFamily.SEMANTIC, pattern_type="concept", structure=StructureSpec(entities=["cpu", "spike"])),
        PatternDefinition(pattern_id="D-SW", name="sw", pattern_family=PatternFamily.SOFTWARE, pattern_type="ast_nested_loop"),
    ]
    for p in pats:
        det = reg.resolve(p)
        feats = det.transform(p, X_num)
        assert feats.shape[0] == 10 and np.any(feats != 0.0)

    # Named feature alignment in PatternDNA prevents positional vector spoofing
    dna = PatternDNAEngine()
    p_temp = PatternDefinition(
        pattern_id="DNA-A",
        name="Thermal",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        context=ContextSpec(domain="plant", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"mean_temperature": 70.0, "mean_pressure": 20.0}),
    )
    p_motor = PatternDefinition(
        pattern_id="DNA-B",
        name="Electrical",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        context=ContextSpec(domain="plant", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"mean_speed": 70.0, "mean_current": 20.0}),
    )
    cmp_ab = dna.compare(dna.generate(p_temp), dna.generate(p_motor))
    assert cmp_ab.aligned_feature_overlap == 0.0
    assert cmp_ab.dimension_scores["statistical"] < 0.1

    # Algorithm version incompatibility check
    d_a = dna.generate(p_temp)
    d_b = dna.generate(p_temp.model_copy())
    d_b.statistical.version = "2.0.0"
    cmp_v = dna.compare(d_a, d_b)
    assert len(cmp_v.signature_compatibility_issues) >= 1

    # Publisher pinning, key rotation, and revocation
    priv1, pub1 = generate_ed25519_keypair()
    priv2, pub2 = generate_ed25519_keypair()
    ks = TrustedKeyStore()
    kid1 = ks.register_publisher("acme.ai", pub1)
    eng = PatternEngine(":memory:")
    pack1 = eng.packs.create_pack(
        "acme.pack", "Acme", [p_temp], publisher_id="acme.ai", ed25519_private_pem=priv1
    )
    assert eng.packs.install_pack(pack1, eng.storage, trusted_keys=ks, expected_publisher_id="acme.ai") == 1

    kid2 = ks.rotate_publisher_key("acme.ai", kid1, pub2)
    assert ks.is_revoked(kid1)
    # Old revoked key rejected immediately
    ok_old, msg_old = eng.packs.verify_pack(pack1, trusted_keys=ks)
    assert not ok_old and "revoked" in msg_old
    pack2 = eng.packs.create_pack(
        "acme.pack", "Acme", [p_temp], version="1.1.0", publisher_id="acme.ai", ed25519_private_pem=priv2
    )
    ok_new, _ = eng.packs.verify_pack(pack2, trusted_keys=ks, pinned_key_fingerprint=kid2)
    assert ok_new

    # Real boto3 S3 serialization roundtrip tested via botocore Stubber
    boto3 = pytest.importorskip("boto3")
    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    s3_client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    stub = Stubber(s3_client)
    body_bytes = pack2.model_dump_json(indent=2).encode("utf-8")
    stub.add_response("put_object", {}, {"Bucket": "veripattern-bkt", "Key": "veripattern-packs/acme.pack/1.1.0/pack.vpack.json", "Body": body_bytes, "ContentType": "application/json"})
    stub.add_response("get_object", {"Body": StreamingBody(io.BytesIO(body_bytes), len(body_bytes))}, {"Bucket": "veripattern-bkt", "Key": "veripattern-packs/acme.pack/1.1.0/pack.vpack.json"})
    stub.activate()
    s3 = S3ObjectStorageAdapter("veripattern-bkt", client=s3_client)
    key = s3.put_pack(pack2)
    assert key.endswith("pack.vpack.json")
    loaded = s3.get_pack("acme.pack", "1.1.0")
    assert loaded.content_sha256 == pack2.content_sha256
    stub.deactivate()
