# Universal Pattern Specification (v1.0.0)

## 1. Overview

The **Universal Pattern Envelope** (`upi.core.models.PatternDefinition`) is a language-independent JSON Schema–validated representation for machine-discovered knowledge.

## 2. Top-Level Sections

1. **Identity:** `envelope_version`, `pattern_id`, `name`, `description`, `pattern_family`, `pattern_type`, `version`, `parent_pattern_id`, `related_pattern_ids`, `created_at`, `updated_at`, `contributor`, `license`, `visibility`, `tenant_id`, `algorithm_id`, `algorithm_version`.
2. **Structure (`StructureSpec`):** `abstract_structure`, `entities`, `attributes`, `events`, `relationships`, `sequences`, `hierarchy`, `constraints`, `invariants`.
3. **Context (`ContextSpec`):** `domain`, `modality`, `initial_conditions`, `environmental_conditions`, `operating_conditions`, `applicability_conditions`, `preconditions`, `exclusions`, `known_limitations`.
4. **Representations (`RepresentationBundle`):** Typed representations (`symbolic`, `numerical_features`, `temporal`, `graph`, `semantic`, `embedding`, `multimodal`, `detector_id`).
5. **Outcomes (`OutcomeSpec`):** `observed_outcome`, `expected_outcome`, `alternative_outcomes`, `time_to_outcome_seconds`, `confidence`, `uncertainty`, `outcome_distribution`, `associated_conditions`, `is_causal_claim` (defaults to `False`).
6. **Evidence Summary (`EvidenceSummary`)** + separate `EvidenceBundle` records (`positive`, `negative`, `boundary`, `contradictory`).
7. **Lifecycle (`LifecycleSpec`):** `discovery_state`, `evaluation_state`, `verification_state`, `version_history`, `evolution_history`, `deprecated`, `deprecation_reason`, `review_status`.
8. **Confidence (`ConfidenceDimensions`):** 12 independent quality dimensions with `calculation_notes`.

## 3. Interoperability

- Formal JSON Schema: `upi.core.serialization.export_envelope_json_schema()` or `GET /schema/envelope`.
- JSON-LD export: `upi.core.serialization.to_json_ld(pattern)`.
- W3C PROV-O export: `upi.core.serialization.to_prov_o(pattern)`.
