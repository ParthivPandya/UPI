"""Human-readable and machine-readable explanation engine for discovery, validation, and matching."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import EvaluationRecord, EvidenceBundle, EvidencePolarity, PatternDefinition
from veripattern.matching.engine import MatchResult


class PatternExplanation(BaseModel):
    """Structured explanation explicitly separating algorithmic evidence from causal claims."""

    pattern_id: str
    summary: str
    discovered_by: str
    contributing_features: list[str] = Field(default_factory=list)
    supporting_evidence_count: int = 0
    contradicting_evidence_count: int = 0
    conditions_that_matter: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    additional_evidence_required: list[str] = Field(default_factory=list)
    causal_disclaimer: str = (
        "Algorithmic/statistical explanation only. Correlation or temporal precedence does NOT prove causation."
    )


class PatternExplanationEngine:
    """Produces transparent explanations for any pattern, evaluation, or match."""

    def explain_pattern(
        self,
        pattern: PatternDefinition,
        *,
        evidences: list[EvidenceBundle] | None = None,
        latest_eval: EvaluationRecord | None = None,
    ) -> PatternExplanation:
        evs = evidences or []
        pos = sum(1 for e in evs if e.polarity == EvidencePolarity.POSITIVE) + pattern.evidence.positive_count
        neg = sum(1 for e in evs if e.polarity in (EvidencePolarity.NEGATIVE, EvidencePolarity.CONTRADICTORY))

        features = list(pattern.structure.attributes) + list((pattern.representations.numerical_features or {}).keys())
        needed: list[str] = []
        if latest_eval and latest_eval.failed_gates:
            needed.extend(f"Resolve failed validation gate: {g}" for g in latest_eval.failed_gates)
        if len(pattern.evidence.dataset_refs) < 2:
            needed.append("Independent replication on at least one separate dataset.")

        summary = (
            f"Pattern '{pattern.name}' ({pattern.pattern_id}) was discovered by {pattern.algorithm_id} "
            f"in domain '{pattern.context.domain}' ({pattern.context.modality.value}). "
            f"Current verification state: {pattern.lifecycle.verification_state.value}."
        )

        return PatternExplanation(
            pattern_id=pattern.pattern_id,
            summary=summary,
            discovered_by=f"{pattern.algorithm_id}@{pattern.algorithm_version}",
            contributing_features=sorted(set(features)),
            supporting_evidence_count=pos,
            contradicting_evidence_count=neg,
            conditions_that_matter=pattern.context.applicability_conditions + pattern.context.preconditions,
            limitations=pattern.context.known_limitations + pattern.evidence.known_limitations,
            additional_evidence_required=needed,
        )

    def explain_match(self, match: MatchResult) -> dict[str, Any]:
        return {
            "pattern_id": match.pattern.pattern_id,
            "strategy": match.strategy,
            "score": match.score,
            "classification": match.classification,
            "applicable": match.applicable,
            "reasons": match.reasons,
            "warnings": match.warnings,
            "matching_dimensions": match.dna_comparison.matching_dimensions if match.dna_comparison else [],
            "mismatching_dimensions": match.dna_comparison.mismatching_dimensions if match.dna_comparison else [],
        }
