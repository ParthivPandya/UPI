"""Tests for Contradiction Engine, Pattern Composition Grammar, and Immutable Evolution."""

from veripattern.core.models import (
    ContextSpec,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
)
from veripattern.sdk.engine import PatternEngine


def test_contradiction_preserves_both_patterns_and_classifies():
    eng = PatternEngine(":memory:")
    p1 = PatternDefinition(
        pattern_id="P-POS",
        name="Positive temp-failure",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["temp", "failure"]),
        context=ContextSpec(domain="arctic_sensors"),
        representations=RepresentationBundle(numerical_features={"pearson_r": 0.8}),
        outcomes=OutcomeSpec(observed_outcome="positive_covarying"),
    )
    p2 = PatternDefinition(
        pattern_id="P-NEG",
        name="Negative temp-failure",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["temp", "failure"]),
        context=ContextSpec(domain="desert_sensors"),
        representations=RepresentationBundle(numerical_features={"pearson_r": -0.8}),
        outcomes=OutcomeSpec(observed_outcome="negative_covarying"),
    )
    eng.register(p1)
    eng.register(p2)
    analysis = eng.analyze_contradiction("P-POS", "P-NEG")
    assert analysis.is_contradiction is True
    assert analysis.classification == "valid_under_different_conditions"
    assert analysis.preserved_both is True
    assert eng.get_pattern("P-POS") is not None
    assert eng.get_pattern("P-NEG") is not None


def test_composition_grammar():
    eng = PatternEngine(":memory:")
    pa = PatternDefinition(
        pattern_id="PA",
        name="Auth Fail",
        pattern_family=PatternFamily.SEQUENTIAL,
        pattern_type="state_transition",
        lifecycle={"verification_state": VerificationState.VERIFIED},
    )
    pb = PatternDefinition(
        pattern_id="PB",
        name="Account Lock",
        pattern_family=PatternFamily.SEQUENTIAL,
        pattern_type="state_transition",
        lifecycle={"verification_state": VerificationState.VERIFIED},
    )
    eng.register(pa)
    eng.register(pb)
    res = eng.compose(["PA", "PB"], grammar="PA when retries>3 -> PB", order_support_ratio=0.8)
    assert res.order_matters is True
    assert res.evidence_supported is True
    assert res.composed_pattern.pattern_family == PatternFamily.COMPOSED


def test_evolution_lifecycle_and_version_history():
    eng = PatternEngine(":memory:")
    p = PatternDefinition(
        pattern_id="P-EVO",
        name="Base Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="regime",
    )
    eng.register(p)
    eng.evolution.update(p, rationale="Refined bounds")
    children = eng.evolution.split(p, [{"name": "Sub A"}, {"name": "Sub B"}], rationale="Bimodal split")
    assert len(children) == 2
    assert p.lifecycle.deprecated is True

    merged = eng.evolution.merge(children, merged_name="Merged AB")
    assert merged.pattern_id.startswith("VP-PAT")

    eng.evolution.retire(merged, reason="Superseded")
    assert merged.lifecycle.verification_state == VerificationState.RETIRED
    eng.evolution.revive(merged, reason="New evidence arrived")
    assert merged.lifecycle.deprecated is False

    versions = eng.list_versions("P-EVO")
    assert len(versions) >= 3
