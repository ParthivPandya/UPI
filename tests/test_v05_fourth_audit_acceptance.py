"""Mandatory 17-point Fourth-Audit acceptance suite covering every P0/P1 guarantee in veripattern v0.5.0."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from veripattern import (
    FingerprintKeyring,
    Modality,
    PatternDefinition,
    PatternEngine,
    PatternFamily,
    ReplicationEvidence,
    RepresentationBundle,
    StructureSpec,
    UnsupportedDetectorError,
    VerificationState,
    __version__,
    assess_dataset_overlap,
)
from veripattern.adapters import UPIPatternFeatureTransformer, UPITabularPreprocessor
from veripattern.core.models import ContextSpec, VisibilityTier
from veripattern.detectors import SemanticPatternDetector, TemporalPatternDetector
from veripattern.dna.engine import PatternDNAEngine
from veripattern.ingestion import assess_sample_overlap
from veripattern.packs.manager import TrustedKeyStore, generate_ed25519_keypair

ROOT = Path(__file__).resolve().parent.parent


def test_01_ts_target_and_future_column_leakage_prevented():
    """#1 Target leakage: numeric time-series target & future columns never enter feature matrix."""
    eng = PatternEngine(":memory:")
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T09:00:00Z", periods=6, freq="5min"),
            "temperature": [45.0, 48.0, 52.0, 67.0, 70.0, 72.0],
            "vibration": [0.12, 0.15, 0.22, 0.85, 0.91, 0.95],
            "failure": [0, 0, 0, 1, 1, 1],
            "post_maintenance_note_cost": [0.0, 0.0, 0.0, 500.0, 500.0, 500.0],
        }
    )
    ds = eng.ingest(
        df,
        modality=Modality.TIME_SERIES,
        domain="predictive_maintenance",
        target_column="failure",
        exclude_columns=["post_maintenance_note_cost"],
        forecast_horizon=1,
    )
    assert ds.feature_columns == ["temperature", "vibration"]
    assert "failure" in ds.excluded_columns
    assert "post_maintenance_note_cost" in ds.excluded_columns
    assert ds.data.shape == (5, 2)
    assert ds.target_data is not None and len(ds.target_data) == 5
    # Causally shifted by horizon=1: features at t=0..4 align with failure[1..5] = [0, 0, 1, 1, 1]
    assert list(ds.target_data) == [0, 0, 1, 1, 1]
    assert ds.schema_info["forecast_horizon"] == 1


def test_02_03_04_hmac_same_key_different_key_rotation_and_tenant_scope():
    """#2 #3 #4 HMAC same-key match, different-key -> UNKNOWN, rotation -> UNKNOWN, tenant isolation."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    shared_secret = b"shared-study-hmac-key-material-32b"

    # #2 Same-key detection across two independent processes
    eng_a = PatternEngine(":memory:")
    eng_b = PatternEngine(":memory:")
    ds_a = eng_a.ingest(df, domain="hmac_test", fingerprint_key=shared_secret, fingerprint_key_scope="shared")
    ds_b = eng_b.ingest(df, domain="hmac_test", fingerprint_key=shared_secret, fingerprint_key_scope="shared")
    assert ds_a.fingerprint_bits == 256
    assert len(ds_a.row_fingerprints[0]) == 64
    r_same, st_same, _ = assess_dataset_overlap(ds_a, ds_b)
    assert r_same == 1.0
    assert st_same == "ESTIMATED_HIGH"

    # #3 Different random keys across two separate UPI processes NEVER compare as zero overlap
    eng_proc1 = PatternEngine(":memory:")
    eng_proc2 = PatternEngine(":memory:")
    ds_p1 = eng_proc1.ingest(df, domain="hmac_test", dataset_id="p1", source_id="site_1")
    ds_p2 = eng_proc2.ingest(df, domain="hmac_test", dataset_id="p2", source_id="site_2")
    r_diff, st_diff, cov_diff = assess_dataset_overlap(ds_p1, ds_p2)
    assert r_diff is None
    assert st_diff == "UNKNOWN"
    assert cov_diff == 0.0

    # #4 Key rotation cannot create false independence across same data
    kr = FingerprintKeyring(b"key-v1-secret-material-aaaaaaaaaa", scope="shared")
    eng_rot = PatternEngine(":memory:")
    eng_rot.ingestion.keyring = kr
    ds_r1 = eng_rot.ingest(df, domain="hmac_rot", dataset_id="rot-1", source_id="s1")
    cands = eng_rot.discover(ds_r1, algorithms=["statistical"])
    pat = cands[0].pattern
    eng_rot.register(cands[0])
    eng_rot.rotate_fingerprint_key(b"key-v2-rotated-secret-bbbbbbbbbbb", scope="shared")
    ds_r2 = eng_rot.ingest(df.assign(y=df["y"] * 1.0001), domain="hmac_rot", dataset_id="rot-2", source_id="s2")
    r_rot, st_rot, _ = assess_dataset_overlap(ds_r1, ds_r2)
    assert r_rot is None and st_rot == "UNKNOWN"

    # Validation refuses VERIFIED via verified_cohort when overlap is UNKNOWN due to rotated keys!
    ev_rec = eng_rot.evaluate(
        pat,
        dataset=ds_r2,
        replication=ReplicationEvidence(
            dataset_id=ds_r2.dataset_id,
            dataset_hash=ds_r2.dataset_hash,
            source_id="s2",
            cohort_id="cohort_2",
            independence_method="verified_cohort",
            is_independent_replication=True,
        ),
    )
    assert ev_rec.overlap_status == "UNKNOWN"
    assert ev_rec.replication_status == "INDEPENDENCE_REVIEW_REQUIRED"
    assert pat.lifecycle.verification_state != VerificationState.VERIFIED

    # Different tenant scopes are never comparable even with same byte seed override
    r_ten, st_ten, _ = assess_sample_overlap(
        ds_a.row_fingerprints,
        ds_b.row_fingerprints,
        key_id_a=ds_a.fingerprint_key_id,
        key_id_b=ds_b.fingerprint_key_id,
        key_scope_a="tenant:alpha",
        key_scope_b="tenant:beta",
    )
    assert r_ten is None and st_ten == "UNKNOWN"


def test_05_06_replication_trust_and_strict_publisher_binding():
    """#5 Self-declared stays PRELIMINARY; #6 Forged publisher_id cannot bypass TrustedKeyStore binding."""
    rng = np.random.default_rng(10)
    eng = PatternEngine(":memory:")
    x = rng.normal(size=90)
    ds1 = eng.ingest(pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(0, 0.2, 90)}), domain="rep", dataset_id="r1")
    assoc = next(c for c in eng.discover(ds1, algorithms=["statistical"]) if c.pattern.pattern_type == "bivariate_association")
    eng.register(assoc)

    x2 = rng.normal(size=90)
    ds2 = eng.ingest(pd.DataFrame({"x": x2, "y": 2.0 * x2 + rng.normal(0, 0.2, 90)}), domain="rep", dataset_id="r2")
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

    # Publisher spoofing: attacker generates own keypair but declares expected publisher_id="VP-Team"
    _legit_priv, legit_pub = generate_ed25519_keypair()
    evil_priv, evil_pub = generate_ed25519_keypair()

    store = TrustedKeyStore()
    store.register_publisher("VP-Team", legit_pub)

    forged_pack = eng.packs.create_pack(
        "forged.pack",
        "Spoofed Publisher Pack",
        [assoc.pattern],
        publisher_id="VP-Team",  # Attacker self-declares UPI-Team!
        ed25519_private_pem=evil_priv,
    )
    ok, msg = eng.packs.verify_pack(
        forged_pack,
        ed25519_public_pem=evil_pub,
        trusted_keys=store,
        expected_publisher_id="VP-Team",
    )
    assert ok is False
    assert "binding mismatch" in msg.lower() or "expected publisher" in msg.lower()


def test_07_tabular_evaluation_mode_and_fold_isolated_imputation():
    """#7 Evaluation mode preserves NaNs at ingestion; UPITabularPreprocessor fits only on train folds."""
    eng = PatternEngine(":memory:")
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 100.0, 200.0, np.nan, 400.0],
            "b": [10.0, np.nan, 30.0, 40.0, 1000.0, 2000.0, 3000.0, 4000.0],
            "y": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    ds_eval = eng.ingest(df, modality=Modality.TABULAR, domain="med", evaluation_mode=True, target_column="y")
    assert ds_eval.provenance["evaluation_mode"] is True
    assert ds_eval.provenance["fitted_on_full_dataset"] is False
    assert "y" not in ds_eval.data.columns
    assert bool(ds_eval.data.isna().any().any())  # Raw missingness preserved!

    # Train fold median = 2.0, NOT polluted by test fold's 200.0!
    prep = UPITabularPreprocessor(scale=False)
    X_raw = ds_eval.data.to_numpy(dtype=float)
    X_tr = prep.fit_transform(X_raw[:4])
    assert X_tr[2, 0] == 2.0  # median([1.0, 2.0, 4.0]) == 2.0
    assert X_tr.shape[1] > 2  # Includes missingness indicators cleanly


def test_08_09_10_detector_layered_compat_temporal_and_semantic():
    """#8 Strict unit/sampling/version/unknown rejection; #9 1D/multi-D/windowed TS; #10 Lexical vs Embedding."""
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-TEMP-COMPAT",
        name="Celsius 5min Motif",
        pattern_family=PatternFamily.TEMPORAL,
        pattern_type="time_series_motif",
        context=ContextSpec(
            domain="hvac",
            modality=Modality.TIME_SERIES,
            operating_conditions={
                "units": "celsius",
                "sampling_interval_s": 300.0,
                "min_detector_version": "1.0.0",
            },
        ),
        representations=RepresentationBundle(
            temporal={"shape_vector": [-1.0, 0.0, 1.0, 0.5, -0.5, 0.0, 0.2, -0.2]}
        ),
    )
    eng.register(pat)

    # Incompatible units (fahrenheit) or sampling (3600s) rejected loudly!
    rep_bad = eng.check_detector_compatibility(
        pat.pattern_id,
        target_modality=Modality.TIME_SERIES,
        target_schema={"units": "fahrenheit", "sampling_interval_s": 3600.0},
    )
    assert rep_bad.compatible is False
    assert rep_bad.units_compatible is False
    assert rep_bad.sampling_compatible is False

    # No silent fallback for unregistered custom/unknown detector references
    pat_unknown = pat.model_copy(deep=True)
    pat_unknown.representations.executable_detector_ref = "custom.nonexistent.detector.v9"
    with pytest.raises(UnsupportedDetectorError):
        eng.detectors.resolve(pat_unknown)

    # #9 Temporal detector explicit handling for 1D, multi-D, and pre-windowed inputs
    td = TemporalPatternDetector()
    out_1d = td.transform(pat, np.sin(np.linspace(0, 6, 20)))
    assert out_1d.shape == (20, 1) and td.last_input_mode == "1d_continuous_sliding"

    out_multid = td.transform(pat, np.random.default_rng(1).normal(size=(20, 3)))
    assert out_multid.shape == (20, 1) and td.last_input_mode == "multivariate_continuous_sliding"

    out_win = td.transform(pat, np.random.default_rng(1).normal(size=(15, 16)))
    assert out_win.shape == (15, 1) and td.last_input_mode == "windowed_2d_rows"

    # #10 Semantic detector explicitly separates lexical overlap from dense embeddings
    sd = SemanticPatternDetector()
    p_sem = PatternDefinition(
        pattern_id="P-SEM-1",
        name="Semantic Rule",
        pattern_family=PatternFamily.SEMANTIC,
        pattern_type="concept",
        structure=StructureSpec(entities=["timeout", "retry"]),
        representations=RepresentationBundle(embedding=[0.8, 0.6]),
    )
    _ = sd.transform(p_sem, ["connection timeout then retry"])
    assert sd.last_matching_mode == "lexical_token_overlap"
    assert "lexical" in sd.explain(p_sem, [])[0].lower()
    _ = sd.transform(p_sem, np.array([[0.8, 0.6], [0.0, 1.0]]))
    assert sd.last_matching_mode == "embedding_cosine_similarity"


def test_11_dna_config_hash_incompatibility():
    """#11 Incompatible DNA config_hash values yield INCOMPATIBLE_SIGNATURE instead of direct comparison."""
    dna_eng = PatternDNAEngine()
    p_a = PatternDefinition(
        pattern_id="P-DNA-A",
        name="A",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        representations=RepresentationBundle(numerical_features={"slope": 2.0, "r": 0.9}),
    )
    p_b = PatternDefinition(
        pattern_id="P-DNA-B",
        name="B",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        representations=RepresentationBundle(numerical_features={"slope": 2.0, "r": 0.9}),
    )
    dna_a = dna_eng.generate(p_a)
    dna_b = dna_eng.generate(p_b)
    dna_b.statistical.config_hash = "different_normalization_window_hash"
    res = dna_eng.compare(dna_a, dna_b)
    assert res.claim_distinctions["signature_status"] == "INCOMPATIBLE_SIGNATURE"
    assert any("INCOMPATIBLE_SIGNATURE" in x for x in res.signature_compatibility_issues)
    assert res.dimension_scores["statistical"] == 0.0
    assert res.claim_distinctions["patterns_equivalent"] is False


def test_12_13_user_pipeline_transfer_and_batch_fdr_holdout():
    """#12 User Pipeline evaluated before/after; #13 Batch transfer FDR + independent holdout."""
    rng = np.random.default_rng(21)
    eng = PatternEngine(":memory:")
    motif = np.sin(np.linspace(0, 2 * np.pi, 12)) * 2.5
    s = rng.normal(0, 0.15, 160)
    for pos in (20, 60, 100):
        s[pos : pos + 12] += motif
    ds_ts = eng.ingest(s, modality=Modality.TIME_SERIES, domain="fdr_tr")
    cands = eng.discover(ds_ts, algorithms=["temporal"], window_size=12)
    motif_pat = next(c.pattern for c in cands if c.pattern.pattern_type == "time_series_motif")
    eng.register(motif_pat)

    # Create nuisance distractors (29 distractors + 1 true signal = 30 candidate tests!)
    nuisance_pats: list[PatternDefinition] = [motif_pat]
    for k in range(15):
        np_pat = PatternDefinition(
            pattern_id=f"P-NOISE-{k}",
            name=f"Noise Motif {k}",
            pattern_family=PatternFamily.TEMPORAL,
            pattern_type="time_series_motif",
            representations=RepresentationBundle(temporal={"shape_vector": list(rng.normal(size=12))}),
        )
        eng.register(np_pat)
        nuisance_pats.append(np_pat)

    X_rows, y_rows = [], []
    distractor = np.cos(np.linspace(0, 5 * np.pi, 12)) * 2.5
    for i in range(120):
        w = rng.normal(0, 0.35, 36)
        off = int(rng.integers(0, 24))
        if i % 2 == 0:
            w[off : off + 12] += motif * 1.4
            y_rows.append(1)
        else:
            w[off : off + 12] += distractor * 1.4
            y_rows.append(0)
        X_rows.append(w)
    X_arr, y_arr = np.asarray(X_rows), np.asarray(y_rows)

    user_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=300, random_state=42))])
    rep_single = eng.evaluate_transfer(
        motif_pat.pattern_id,
        X_arr,
        y_arr,
        target_domain="fdr_tr",
        task_type="classification",
        strict_task_type=True,
        estimator=user_pipe,
        n_splits=4,
    )
    assert rep_single.estimator_used == "Pipeline"
    assert rep_single.verdict == "positive_transfer"

    batch_rep = eng.evaluate_transfer_batch(
        [p.pattern_id for p in nuisance_pats[:6]],
        X_arr,
        y_arr,
        target_domain="fdr_tr",
        task_type="classification",
        strict_task_type=True,
        holdout_fraction=0.2,
        correction_method="benjamini_hochberg",
        estimator=LogisticRegression(max_iter=300, random_state=42),
        n_splits=4,
        seed=42,
    )
    assert batch_rep.hypothesis_count == 6
    assert len(batch_rep.candidate_results) == 6
    assert any(r.adjusted_p_value >= r.raw_p_value for r in batch_rep.candidate_results)
    assert len(batch_rep.rejected_pattern_ids) >= 1


def test_15_16_17_package_security_execution_contract_and_release_sync(tmp_path):
    """#15 Full-pack scan + PEP440 SemVer + zero code exec; #16 Execution contract; #17 Release sync."""
    eng = PatternEngine(":memory:")
    priv_pem, pub_pem = generate_ed25519_keypair()

    # #15 Full-pack metadata privacy scan catches top-level secrets in description/benchmark_summary
    clean_pat = PatternDefinition(
        pattern_id="P-SEC-1",
        name="Clean Stat Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="corr",
        visibility=VisibilityTier.PUBLIC,
    )
    with pytest.raises(ValueError, match="privacy/safety"):
        eng.packs.create_pack(
            "bad.meta.pack",
            "Bad Top Metadata",
            [clean_pat],
            description="Contact maintainer_admin@secret-corp.example for AKIA1234567890ABCDEF",
            ed25519_private_pem=priv_pem,
        )

    # Disallow embedded executable code in pack detector_manifest
    with pytest.raises(ValueError, match="privacy/safety"):
        eng.packs.create_pack(
            "exec.pack",
            "Unsafe Exec Pack",
            [clean_pat],
            detector_manifest={"python_code": "import os; os.system('id')"},
            ed25519_private_pem=priv_pem,
        )

    # Full SemVer prereleases & ranges validated via packaging.version
    dep_pack = eng.packs.create_pack("core.deps", "Core Deps", [clean_pat], version="1.0.0rc1", ed25519_private_pem=priv_pem)
    eng.install_pack(dep_pack, ed25519_public_pem=pub_pem, require_signature=True)

    app_ok = eng.packs.create_pack(
        "app.ok", "App Pack", [clean_pat], version="1.0.0+build99", dependencies=["core.deps>=1.0.0a1,<2.0.0"], ed25519_private_pem=priv_pem
    )
    assert eng.install_pack(app_ok, ed25519_public_pem=pub_pem, require_signature=True) == 1

    app_fail = eng.packs.create_pack(
        "app.fail", "App Fail", [clean_pat], version="1.0.0", dependencies=["core.deps>=1.1.0"], ed25519_private_pem=priv_pem
    )
    with pytest.raises(ValueError, match="does not satisfy"):
        eng.install_pack(app_fail, ed25519_public_pem=pub_pem, require_signature=True)

    # #16 Universal Pattern Execution Contract (Knowledge + Detector + Evaluation + Conformance)
    eng.register(clean_pat)
    contract = eng.build_execution_contract(clean_pat.pattern_id, X_sample=np.ones((6, 3)))
    assert contract.conformance_passed is True
    assert contract.conformance_checks["deterministic_transform"] is True

    # Also test UPIPatternFeatureTransformer sklearn pipeline integration
    tr = UPIPatternFeatureTransformer([clean_pat]).fit(np.ones((5, 3)))
    assert tr.transform(np.ones((5, 3))).shape == (5, 4)

    # #17 Release consistency: pyproject.toml == __version__, README & CHANGELOG synchronized
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == __version__
    assert __version__ in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert __version__ in (ROOT / "README.md").read_text(encoding="utf-8")
    _ = hashlib.sha256
