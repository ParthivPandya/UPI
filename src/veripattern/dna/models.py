"""Data models for Pattern DNA and multi-dimensional similarity results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SignatureEntry(BaseModel):
    """Independently versioned signature for one Pattern DNA dimension."""

    version: str = "1.0.0"
    algorithm_id: str = "veripattern.dna.encoder.v1"
    config_hash: str = ""
    present: bool = False
    fingerprint: str = ""
    tokens: list[str] = Field(default_factory=list)
    numeric_vector: list[float] = Field(default_factory=list)
    named_features: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PatternDNA(BaseModel):
    """8-dimensional typed Pattern DNA."""

    dna_schema_version: str = "1.0.0"
    pattern_id: str
    pattern_version: str = "1.0.0"
    structural: SignatureEntry = Field(default_factory=SignatureEntry)
    semantic: SignatureEntry = Field(default_factory=SignatureEntry)
    temporal: SignatureEntry = Field(default_factory=SignatureEntry)
    statistical: SignatureEntry = Field(default_factory=SignatureEntry)
    relational: SignatureEntry = Field(default_factory=SignatureEntry)
    context: SignatureEntry = Field(default_factory=SignatureEntry)
    outcome: SignatureEntry = Field(default_factory=SignatureEntry)
    modality: SignatureEntry = Field(default_factory=SignatureEntry)


class DNAComparisonResult(BaseModel):
    """Explainable multi-dimensional DNA comparison with coverage, uncertainty, and mismatch tracking."""

    source_pattern_id: str
    target_pattern_id: str
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    raw_composite_score: float | None = None
    composite_score: float | None = None
    dimension_coverage: float = 0.0
    min_coverage_met: bool = False
    uncertainty: str = "high"  # low | medium | high
    present_dimensions: list[str] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(default_factory=list)
    domain_match: bool = True
    modality_match: bool = True
    matching_dimensions: list[str] = Field(default_factory=list)
    mismatching_dimensions: list[str] = Field(default_factory=list)
    signature_compatibility_issues: list[str] = Field(default_factory=list)
    aligned_feature_overlap: float | None = None
    claim_distinctions: dict[str, Any] = Field(default_factory=dict)
    context_differences: list[str] = Field(default_factory=list)
    confidence_limitations: list[str] = Field(default_factory=list)
    explanation: str = ""
    applicability_note: str = (
        "DNA similarity measures structural/statistical resemblance only; "
        "it does NOT establish target-domain applicability or predictive validity."
    )
