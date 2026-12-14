"""Tests for Universal Pattern Envelope, JSON Schema, JSON-LD, PROV-O, and Pattern DNA."""

from veripattern.core.models import (
    ContextSpec,
    Modality,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    RepresentationBundle,
    StructureSpec,
)
from veripattern.core.serialization import (
    export_envelope_json_schema,
    to_json_ld,
    to_prov_o,
    validate_against_envelope_schema,
)
from veripattern.dna import PatternDNAEngine


def test_envelope_json_schema_validation():
    pat = PatternDefinition(
        name="Test Association",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(abstract_structure="corr(a,b)", attributes=["a", "b"]),
        context=ContextSpec(domain="telemetry", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"pearson_r": 0.91}),
        outcomes=OutcomeSpec(observed_outcome="positive_covarying", is_causal_claim=False),
    )
    schema = export_envelope_json_schema()
    assert "$schema" in schema
    validate_against_envelope_schema(pat.model_dump(mode="json"))


def test_jsonld_and_provo_export():
    pat = PatternDefinition(
        name="Temporal Spike",
        pattern_family=PatternFamily.TEMPORAL,
        pattern_type="time_series_motif",
        algorithm_id="veripattern.temporal.v1",
    )
    pat.evidence.dataset_refs = ["ds-001"]
    jld = to_json_ld(pat)
    assert jld["@id"].startswith("urn:vp:pattern:")
    assert "prov:wasGeneratedBy" in jld

    provo = to_prov_o(pat)
    assert "entity" in provo
    assert "activity" in provo
    assert "wasDerivedFrom" in provo


def test_pattern_dna_generation_and_explainable_comparison():
    dna_engine = PatternDNAEngine()
    p1 = PatternDefinition(
        pattern_id="P1",
        name="Load-Latency",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["load", "latency"]),
        context=ContextSpec(domain="systems", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"pearson_r": 0.88}),
    )
    p2 = PatternDefinition(
        pattern_id="P2",
        name="Temp-Pressure",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["temp", "pressure"]),
        context=ContextSpec(domain="industrial", modality=Modality.TABULAR),
        representations=RepresentationBundle(numerical_features={"pearson_r": 0.85}),
    )
    dna1 = dna_engine.generate(p1)
    dna2 = dna_engine.generate(p2)
    cmp = dna_engine.compare(dna1, dna2)
    assert "statistical" in cmp.dimension_scores
    assert any("domain" in d for d in cmp.context_differences)
    assert "does NOT establish" in cmp.applicability_note
