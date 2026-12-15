"""Universal Pattern Envelope and first-class knowledge entities (Pydantic v2)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(UTC)


def new_pattern_id(prefix: str = "VP-PAT") -> str:
    """Generate a globally unique pattern identifier."""
    return f"{prefix}-{uuid4().hex[:12].upper()}"


class Modality(str, Enum):
    TABULAR = "tabular"
    NUMERICAL = "numerical"
    TIME_SERIES = "time_series"
    SEQUENTIAL = "sequential"
    EVENT_STREAM = "event_stream"
    GRAPH = "graph"
    TEXT = "text"
    DOCUMENT = "document"
    CODE = "code"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    SPATIAL = "spatial"
    LOGS = "logs"
    SENSOR = "sensor"
    MULTIMODAL = "multimodal"


class PatternFamily(str, Enum):
    STATISTICAL = "statistical"
    TEMPORAL = "temporal"
    SEQUENTIAL = "sequential"
    STRUCTURAL = "structural"
    SEMANTIC = "semantic"
    MULTIMODAL = "multimodal"
    SOFTWARE = "software"
    COMPOSED = "composed"
    NOVEL = "novel"


class DiscoveryState(str, Enum):
    PROVISIONAL = "provisional"
    CANDIDATE = "candidate"
    REFINED = "refined"
    MERGED = "merged"
    SPLIT = "split"


class EvaluationState(str, Enum):
    UNEVALUATED = "unevaluated"
    IN_PROGRESS = "in_progress"
    EVALUATED = "evaluated"
    RECALIBRATED = "recalibrated"


class VerificationState(str, Enum):
    DISCOVERED = "discovered"
    CANDIDATE = "candidate"
    UNVERIFIED = "unverified"
    EVALUATED = "evaluated"
    PRELIMINARY = "preliminary"
    REPLICATED = "replicated"
    VERIFIED = "verified"
    CONTEXTUAL = "contextual"
    CONTESTED = "contested"
    CONTRADICTED = "contradicted"
    REJECTED = "rejected"
    REVALIDATION_REQUIRED = "revalidation_required"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class ReplicationTrustTier(str, Enum):
    CALLER_ASSERTED = "CALLER_ASSERTED"
    ISSUER_IDENTIFIED = "ISSUER_IDENTIFIED"
    CRYPTOGRAPHICALLY_ATTESTED = "CRYPTOGRAPHICALLY_ATTESTED"
    INDEPENDENTLY_AUDITED = "INDEPENDENTLY_AUDITED"


class VisibilityTier(str, Enum):
    PUBLIC = "public"
    ORGANIZATION = "organization"
    PRIVATE = "private"
    CONFIDENTIAL_EVIDENCE = "confidential_evidence"


class RelationshipType(str, Enum):
    EQUIVALENT = "equivalent"
    SIMILAR = "similar"
    DERIVED_FROM = "derived_from"
    SPECIALIZES = "specializes"
    GENERALIZES = "generalizes"
    CONTRADICTS = "contradicts"
    CONTEXT_VARIANT = "context_variant"
    COMPOSED_OF = "composed_of"
    SPLIT_INTO = "split_into"
    MERGED_INTO = "merged_into"
    CO_OCCURS = "co_occurs"


class EvidencePolarity(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    BOUNDARY = "boundary"
    CONTRADICTORY = "contradictory"


class EvidenceClassification(str, Enum):
    OBSERVATIONAL_ASSOCIATION = "observational_association"
    PREDICTIVE_RELATIONSHIP = "predictive_relationship"
    CAUSAL_HYPOTHESIS = "causal_hypothesis"
    EXPERIMENTALLY_SUPPORTED_CAUSAL = "experimentally_supported_causal"


class StructureSpec(BaseModel):
    """Abstract structural specification of a pattern."""

    abstract_structure: str = ""
    entities: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    sequences: list[list[str]] = Field(default_factory=list)
    hierarchy: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    invariants: list[str] = Field(default_factory=list)


class ContextSpec(BaseModel):
    """Contextual boundaries and applicability conditions."""

    domain: str = "general"
    modality: Modality = Modality.TABULAR
    initial_conditions: dict[str, Any] = Field(default_factory=dict)
    environmental_conditions: dict[str, Any] = Field(default_factory=dict)
    operating_conditions: dict[str, Any] = Field(default_factory=dict)
    applicability_conditions: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)


class RepresentationBundle(BaseModel):
    """Multiple typed representations—never collapsed into a single embedding."""

    symbolic: dict[str, Any] | None = None
    numerical_features: dict[str, float] | None = None
    temporal: dict[str, Any] | None = None
    graph: dict[str, Any] | None = None
    semantic: dict[str, Any] | None = None
    embedding: list[float] | None = None
    multimodal: dict[str, Any] | None = None
    detector_id: str | None = None
    executable_detector_ref: str | None = None


class OutcomeSpec(BaseModel):
    """Observed and expected outcomes with explicit uncertainty and evidence classification."""

    observed_outcome: Any = None
    expected_outcome: Any = None
    alternative_outcomes: list[Any] = Field(default_factory=list)
    time_to_outcome_seconds: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    outcome_distribution: dict[str, float] = Field(default_factory=dict)
    associated_conditions: dict[str, Any] = Field(default_factory=dict)
    is_causal_claim: bool = False  # Correlation != causation guard
    evidence_classification: EvidenceClassification = EvidenceClassification.OBSERVATIONAL_ASSOCIATION


class EvidenceSummary(BaseModel):
    """Lightweight summary embedded in PatternDefinition; full records live in EvidenceBundle."""

    positive_count: int = 0
    negative_count: int = 0
    boundary_count: int = 0
    contradictory_count: int = 0
    independent_replications: int = 0
    dataset_refs: list[str] = Field(default_factory=list)
    dataset_hashes: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    row_fingerprints: list[str] = Field(default_factory=list)
    fingerprint_method: str = "none"  # none | hmac_sha256 | stripped_for_public_pack
    fingerprint_key_id: str = "none"
    fingerprint_key_scope: str = "none"
    fingerprint_coverage: float = 0.0
    sample_count: int = 0
    statistical_assessments: dict[str, Any] = Field(default_factory=dict)
    validation_methodology: str = "unvalidated"
    source_provenance: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)


class LifecycleSpec(BaseModel):
    """Lifecycle, versioning, and governance status."""

    discovery_state: DiscoveryState = DiscoveryState.PROVISIONAL
    evaluation_state: EvaluationState = EvaluationState.UNEVALUATED
    verification_state: VerificationState = VerificationState.UNVERIFIED
    version_history: list[str] = Field(default_factory=list)
    evolution_history: list[dict[str, Any]] = Field(default_factory=list)
    deprecated: bool = False
    deprecation_reason: str | None = None
    review_status: str = "pending_review"


class ConfidenceDimensions(BaseModel):
    """12 independent quality dimensions—never collapsed into a single fake metric."""

    discovery_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    statistical_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    replication_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    sample_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    context_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    temporal_stability: float | None = Field(default=None, ge=0.0, le=1.0)
    dataset_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    predictive_performance: float | None = Field(default=None, ge=0.0, le=1.0)
    calibration: float | None = Field(default=None, ge=0.0, le=1.0)
    transferability: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    calculation_notes: dict[str, str] = Field(default_factory=dict)


class PatternDefinition(BaseModel):
    """
    Universal Pattern Envelope (Section 4 & 5).
    Represents the abstract reusable structure, decoupled from millions of raw occurrences.
    """

    envelope_version: str = "1.0.0"
    pattern_id: str = Field(default_factory=new_pattern_id)
    name: str
    description: str = ""
    pattern_family: PatternFamily
    pattern_type: str
    version: str = "1.0.0"
    parent_pattern_id: str | None = None
    related_pattern_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    contributor: str = "veripattern-discovery-engine"
    license: str = "Apache-2.0"
    visibility: VisibilityTier = VisibilityTier.PUBLIC
    tenant_id: str = "default"
    algorithm_id: str = "manual"
    algorithm_version: str = "1.0.0"

    structure: StructureSpec = Field(default_factory=StructureSpec)
    context: ContextSpec = Field(default_factory=ContextSpec)
    representations: RepresentationBundle = Field(default_factory=RepresentationBundle)
    outcomes: OutcomeSpec = Field(default_factory=OutcomeSpec)
    evidence: EvidenceSummary = Field(default_factory=EvidenceSummary)
    lifecycle: LifecycleSpec = Field(default_factory=LifecycleSpec)
    confidence: ConfidenceDimensions = Field(default_factory=ConfidenceDimensions)
    dna_snapshot: dict[str, Any] | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PatternOccurrence(BaseModel):
    """Individual instance of a pattern observed in a specific dataset."""

    occurrence_id: str = Field(default_factory=lambda: new_pattern_id("VP-OCC"))
    pattern_id: str
    pattern_version: str = "1.0.0"
    dataset_id: str
    dataset_hash: str = ""
    observed_at: datetime = Field(default_factory=utc_now)
    location: dict[str, Any] = Field(default_factory=dict)
    raw_excerpt: dict[str, Any] = Field(default_factory=dict)
    match_score: float = Field(default=1.0, ge=0.0, le=1.0)
    outcome_observed: Any = None
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


class EvidenceBundle(BaseModel):
    """Supporting, negative, boundary, or contradictory observations for a pattern."""

    evidence_id: str = Field(default_factory=lambda: new_pattern_id("VP-EVI"))
    pattern_id: str
    pattern_version: str = "1.0.0"
    polarity: EvidencePolarity
    dataset_id: str
    dataset_hash: str = ""
    split_name: str = "validation"
    source_id: str = ""
    is_independent_replication: bool = False
    cohort_id: str = ""
    collection_period: str = ""
    independence_method: str = "none"
    independence_justification: str = ""
    shared_sample_overlap_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    fingerprint_method: str = "none"
    fingerprint_coverage: float = 0.0
    evaluation_conditions: dict[str, Any] = Field(default_factory=dict)
    sample_count: int = Field(ge=0)
    positive_matches: int = Field(default=0, ge=0)
    negative_matches: int = Field(default=0, ge=0)
    effect_size: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    adjusted_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    correction_method: str | None = None
    hypothesis_count: int = 1
    fdr_accepted: bool | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    notes: str = ""
    methodology: str = "empirical_evaluation"
    evidence_classification: EvidenceClassification = EvidenceClassification.OBSERVATIONAL_ASSOCIATION
    created_at: datetime = Field(default_factory=utc_now)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ApplicabilityProfile(BaseModel):
    """Explicit contexts, domains, and boundaries where a pattern is valid or excluded."""

    profile_id: str = Field(default_factory=lambda: new_pattern_id("VP-APP"))
    pattern_id: str
    valid_domains: list[str] = Field(default_factory=list)
    valid_modalities: list[Modality] = Field(default_factory=list)
    required_features: list[str] = Field(default_factory=list)
    numeric_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    min_sample_size: int = 20
    validated_environments: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)


class DetectorImplementation(BaseModel):
    """Declarative metadata for the algorithm/detector that identifies a pattern."""

    detector_id: str = Field(default_factory=lambda: new_pattern_id("VP-DET"))
    algorithm_id: str
    algorithm_version: str = "1.0.0"
    supported_modalities: list[Modality] = Field(default_factory=list)
    input_requirements: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    complexity: str = "O(n)"
    license: str = "Apache-2.0"
    known_limitations: list[str] = Field(default_factory=list)
    reproducibility_seed: int | None = 42


class EvaluationRecord(BaseModel):
    """Immutable record of an independent test, statistical validation, or benchmark."""

    evaluation_id: str = Field(default_factory=lambda: new_pattern_id("VP-EVL"))
    pattern_id: str
    pattern_version: str = "1.0.0"
    evaluator: str = "veripattern-validation-engine"
    dataset_id: str
    dataset_hash: str = ""
    is_eligible: bool = False
    passed_gates: list[str] = Field(default_factory=list)
    failed_gates: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    leakage_checks: dict[str, bool] = Field(default_factory=dict)
    confidence_dimensions: ConfidenceDimensions = Field(default_factory=ConfidenceDimensions)
    created_at: datetime = Field(default_factory=utc_now)
    reproducibility_config: dict[str, Any] = Field(default_factory=dict)
    overlap_status: str = "UNKNOWN"  # UNKNOWN | ESTIMATED_LOW | ESTIMATED_HIGH | VERIFIED
    fingerprint_method: str = "none"
    fingerprint_key_id: str = "none"
    fingerprint_key_scope: str = "none"
    fingerprint_coverage: float = 0.0
    replication_status: str = "UNKNOWN"  # UNKNOWN | SAME_DATASET | OVERLAPPING | ASSERTED_INDEPENDENT | INDEPENDENCE_REVIEW_REQUIRED | INDEPENDENCE_VERIFIED
    trust_tier: ReplicationTrustTier = ReplicationTrustTier.CALLER_ASSERTED
    meta_analysis: dict[str, Any] = Field(default_factory=dict)


class ReplicationEvidence(BaseModel):
    """Structured declaration of independent replication and sample-overlap provenance."""

    dataset_id: str
    dataset_hash: str = ""
    source_id: str = ""
    cohort_id: str = ""
    collection_period: str = ""
    row_fingerprints: list[str] = Field(default_factory=list)
    fingerprint_key_id: str = "none"
    fingerprint_key_scope: str = "none"
    sample_overlap_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    independence_method: Literal[
        "none", "self_declared", "verified_cohort", "verified_split_archive", "external_audit"
    ] = "none"
    independence_justification: str = ""
    is_independent_replication: bool = False
    issuer_id: str = ""
    auditor_id: str = ""
    reviewer_identity: str = ""
    audit_report_hash: str = ""
    methodology: str = ""
    split_protocol: str = ""
    attestation_expires_at: datetime | None = None
    manifest_key_id: str | None = None
    manifest_signature: str | None = None
    attestation_timestamp: datetime | None = None
    trust_tier: ReplicationTrustTier = ReplicationTrustTier.CALLER_ASSERTED
    trust_note: str = "Signature proves signer key control under local trust store; scientific validity requires independent verification."
    evaluation_conditions: dict[str, Any] = Field(default_factory=dict)
    source_provenance: list[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    """Typed validation request shared across Python SDK, CLI, and REST API."""

    dataset_id: str | None = None
    replication: ReplicationEvidence | None = None
    is_independent_replication: bool | None = None
    shared_sample_overlap_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    source_id: str = ""
    cohort_id: str = ""
    collection_period: str = ""
    independence_method: Literal[
        "none", "self_declared", "verified_cohort", "verified_split_archive", "external_audit"
    ] = "none"
    independence_justification: str = ""
    group_column: str | None = None
    correction_method: Literal["benjamini_hochberg", "bonferroni"] = "benjamini_hochberg"
    hypothesis_count: int | None = Field(default=None, ge=1)
    family_p_values: list[float] | None = None
    p_value_aggregation: Literal["fisher", "stouffer"] = "fisher"
    alpha: float = Field(default=0.05, gt=0.0, le=1.0)
    seed: int = 42
    n_bootstrap: int = Field(default=200, ge=20)
    n_permutations: int = Field(default=200, ge=20)
    require_cryptographic_attestation: bool = False


class DetectorCompatibilityReport(BaseModel):
    """Contract verifying whether a target environment can execute or validate a pattern's detector."""

    pattern_id: str
    detector_id: str | None = None
    algorithm_id: str
    algorithm_version: str
    required_modality: Modality
    target_modality: Modality | None = None
    compatible: bool
    executable_scanner_supported: bool = True
    units_compatible: bool = True
    sampling_compatible: bool = True
    version_compatible: bool = True
    applicability_compatible: bool = True
    missing_features: list[str] = Field(default_factory=list)
    schema_issues: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PatternExecutionContract(BaseModel):
    """Universal 3-part independently versioned execution contract: Knowledge + Detector Spec + Evaluations."""

    contract_version: str = "1.0.0"
    contract_id: str = Field(default_factory=lambda: new_pattern_id("VP-CTR"))
    knowledge: PatternDefinition
    detector_spec: DetectorImplementation
    evaluation_records: list[EvaluationRecord] = Field(default_factory=list)
    conformance_passed: bool = False
    conformance_checks: dict[str, bool] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class PatternApplicabilityReport(BaseModel):
    """Explicit target-dataset applicability check distinguishing similarity from domain/schema fit."""

    pattern_id: str
    target_domain: str
    target_modality: str
    applicable: bool
    coverage_score: float = Field(ge=0.0, le=1.0)
    domain_match: bool
    modality_match: bool
    sample_size_sufficient: bool = True
    missing_features: list[str] = Field(default_factory=list)
    out_of_bounds_features: dict[str, dict[str, float]] = Field(default_factory=dict)
    exclusions_triggered: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recommendation: str = ""


class PatternVersion(BaseModel):
    """Immutable historical snapshot of a PatternDefinition."""

    version_id: str = Field(default_factory=lambda: new_pattern_id("VP-VER"))
    pattern_id: str
    version: str
    parent_version: str | None = None
    operation: str = "create"  # create, update, split, merge, generalize, specialize, retire, revive
    rationale: str = ""
    snapshot: dict[str, Any]
    created_at: datetime = Field(default_factory=utc_now)
    created_by: str = "veripattern-evolution-engine"


class PatternRelationship(BaseModel):
    """Typed directional relationship between two patterns."""

    relationship_id: str = Field(default_factory=lambda: new_pattern_id("VP-REL"))
    source_pattern_id: str
    target_pattern_id: str
    relationship_type: RelationshipType
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    explanation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class PatternReview(BaseModel):
    """Structured community review & benchmark note (separated from scientific VERIFIED gate)."""

    review_id: str = Field(default_factory=lambda: new_pattern_id("VP-REV"))
    reviewer: str
    rating: int = Field(ge=1, le=5)
    comment: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class PatternPack(BaseModel):
    """Distributable, signed, JSON-only collection of patterns (no executable code)."""

    pack_format_version: str = "1.0.0"
    pack_id: str
    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = "VeriPattern Community"
    license: str = "Apache-2.0"
    dependencies: list[str] = Field(default_factory=list)
    patterns: list[PatternDefinition] = Field(default_factory=list)
    relationships: list[PatternRelationship] = Field(default_factory=list)
    benchmark_summary: dict[str, Any] = Field(default_factory=dict)
    reviews: list[PatternReview] = Field(default_factory=list)
    download_count: int = 0
    publisher_id: str = ""
    context_verification_status: str = "unreviewed"  # unreviewed | automatically_checked | reviewed | verified_for_specific_context
    verified_contexts: list[str] = Field(default_factory=list)
    applicability_limitations: list[str] = Field(default_factory=list)
    known_counterexamples: list[str] = Field(default_factory=list)
    negative_transfer_results: list[dict[str, Any]] = Field(default_factory=list)
    validation_datasets: list[str] = Field(default_factory=list)
    independent_replication_count: int = 0
    last_validated_at: datetime | None = None
    compatibility_constraints: dict[str, Any] = Field(default_factory=dict)
    governance: dict[str, Any] = Field(default_factory=dict)
    detector_manifest: dict[str, Any] = Field(default_factory=dict)
    content_sha256: str = ""
    signing_key_id: str | None = None
    signature: str | None = None
    signature_algorithm: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
