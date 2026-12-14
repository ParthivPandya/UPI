"""Negative tests, statistical validation, FDR control, and leakage guards."""

import numpy as np
import pandas as pd

from veripattern.core.models import (
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    PatternDefinition,
    PatternFamily,
    StructureSpec,
    VerificationState,
)
from veripattern.sdk.engine import PatternEngine
from veripattern.validation.engine import benjamini_hochberg


def test_benjamini_hochberg_fdr():
    pvals = [0.001, 0.01, 0.04, 0.5, 0.9]
    rejected = benjamini_hochberg(pvals, alpha=0.05)
    assert rejected[:2] == [True, True]
    assert rejected[3:] == [False, False]


def test_noise_and_same_dataset_never_verified():
    rng = np.random.default_rng(123)
    eng = PatternEngine(":memory:")

    # Pure uncorrelated noise
    df_noise = pd.DataFrame({"a": rng.normal(0, 1, 60), "b": rng.normal(0, 1, 60)})
    ds_noise = eng.ingest(df_noise, modality=Modality.TABULAR, domain="noise", dataset_id="ds-noise")

    fake_pat = PatternDefinition(
        name="Spurious correlation",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["a", "b"]),
    )
    fake_pat.evidence.dataset_refs = ["ds-noise"]
    eng.register(fake_pat)
    rec = eng.evaluate(fake_pat, dataset=ds_noise, seed=123)
    assert rec.is_eligible is False
    assert fake_pat.lifecycle.verification_state != VerificationState.VERIFIED

    # Even with true correlation, evaluating ONLY on the discovery dataset must NOT grant VERIFIED
    x = rng.normal(0, 1, 60)
    df_true = pd.DataFrame({"a": x, "b": 2.0 * x})
    ds_same = eng.ingest(df_true, modality=Modality.TABULAR, domain="real", dataset_id="ds-same")
    cands = eng.discover(ds_same, algorithms=["statistical"])
    assoc = next(c for c in cands if c.pattern.pattern_type == "bivariate_association")
    eng.register(assoc)
    rec_same = eng.evaluate(assoc, dataset=ds_same, seed=123)
    assert rec_same.leakage_checks["no_same_dataset_only"] is False
    assert assoc.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # New dataset hash WITHOUT explicit independence stays PRELIMINARY (never inferred silently)
    x2 = rng.normal(0, 1, 60)
    ds_prelim = eng.ingest(
        pd.DataFrame({"a": x2, "b": 2.0 * x2}),
        modality=Modality.TABULAR,
        domain="real",
        dataset_id="ds-prelim",
        source_id="plant-unknown",
    )
    rec_unverified_rep = eng.evaluate(assoc, dataset=ds_prelim, seed=123)
    assert rec_unverified_rep.replication_status == "UNKNOWN"
    assert assoc.pattern.lifecycle.verification_state != VerificationState.VERIFIED

    # Explicit independent replication on a fresh unseen cohort -> now VERIFIED
    x3 = rng.normal(0, 1, 60)
    ds_ind = eng.ingest(
        pd.DataFrame({"a": x3, "b": 2.0 * x3}),
        modality=Modality.TABULAR,
        domain="real",
        dataset_id="ds-ind",
        source_id="plant-b",
    )
    rec_ind = eng.evaluate(
        assoc,
        dataset=ds_ind,
        is_independent_replication=True,
        source_id="plant-b",
        cohort_id="cohort-2",
        independence_method="verified_cohort",
        seed=123,
    )
    assert rec_ind.is_eligible is True
    assert rec_ind.replication_status == "INDEPENDENCE_VERIFIED"
    assert assoc.pattern.lifecycle.verification_state == VerificationState.VERIFIED


def test_high_contradictory_evidence_blocks_verification():
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        name="Contested rule",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["x", "y"]),
    )
    eng.register(pat)
    eng.add_evidence(
        EvidenceBundle(
            pattern_id=pat.pattern_id,
            polarity=EvidencePolarity.CONTRADICTORY,
            dataset_id="ds-contra",
            sample_count=50,
            negative_matches=45,
        )
    )
    rec = eng.evaluate(pat)
    assert rec.is_eligible is False
    assert pat.lifecycle.verification_state == VerificationState.CONTESTED
