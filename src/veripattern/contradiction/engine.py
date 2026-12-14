"""Explicit contradiction detection that preserves dissenting patterns and explains conflicts."""

from __future__ import annotations

from pydantic import BaseModel

from veripattern.core.models import PatternDefinition, PatternRelationship, RelationshipType, VerificationState
from veripattern.dna.engine import PatternDNAEngine


class ContradictionAnalysis(BaseModel):
    """Structured classification of an apparent contradiction between two patterns."""

    pattern_a_id: str
    pattern_b_id: str
    is_contradiction: bool
    classification: str  # true_contradiction | valid_under_different_conditions | different_populations | different_time_periods | incomplete_evidence | superficial_similarity_only
    explanation: str
    requires_human_review: bool = True
    preserved_both: bool = True


class ContradictionEngine:
    """
    Compares patterns across context, applicability, structure, outcomes, and evidence.
    Never deletes a pattern merely because another disagrees with it.
    """

    def __init__(self, dna_engine: PatternDNAEngine | None = None) -> None:
        self.dna_engine = dna_engine or PatternDNAEngine()

    def analyze(self, pat_a: PatternDefinition, pat_b: PatternDefinition) -> ContradictionAnalysis:
        dna_a = self.dna_engine.generate(pat_a)
        dna_b = self.dna_engine.generate(pat_b)
        comp = self.dna_engine.compare(dna_a, dna_b)

        struct_sim = comp.dimension_scores.get("structural", 0.0)
        stat_sim = comp.dimension_scores.get("statistical", 0.0)
        out_a = pat_a.outcomes.observed_outcome
        out_b = pat_b.outcomes.observed_outcome

        outcomes_conflict = out_a is not None and out_b is not None and str(out_a) != str(out_b)
        # Also detect opposite correlation signs
        feats_a = pat_a.representations.numerical_features or {}
        feats_b = pat_b.representations.numerical_features or {}
        if "pearson_r" in feats_a and "pearson_r" in feats_b and feats_a["pearson_r"] * feats_b["pearson_r"] < -0.25:
            outcomes_conflict = True

        if not outcomes_conflict:
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=False,
                classification="superficial_similarity_only" if struct_sim < 0.5 else "consistent",
                explanation="Observed outcomes do not conflict.",
                requires_human_review=False,
            )

        if struct_sim < 0.4 and stat_sim < 0.4:
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=False,
                classification="superficial_similarity_only",
                explanation="Patterns differ structurally; outcome difference is not a true contradiction.",
                requires_human_review=False,
            )

        # Check context / conditions / domain differences
        if (
            pat_a.context.domain != pat_b.context.domain
            or pat_a.context.environmental_conditions != pat_b.context.environmental_conditions
            or pat_a.context.operating_conditions != pat_b.context.operating_conditions
        ):
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=True,
                classification="valid_under_different_conditions",
                explanation=(
                    f"Outcomes differ ({out_a} vs {out_b}), but operating/environmental/domain conditions differ "
                    f"({pat_a.context.domain} vs {pat_b.context.domain}). Both patterns preserved."
                ),
                requires_human_review=True,
            )

        # Check time period metadata
        tp_a = pat_a.metadata.get("time_period")
        tp_b = pat_b.metadata.get("time_period")
        if tp_a and tp_b and tp_a != tp_b:
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=True,
                classification="different_time_periods",
                explanation=f"Outcomes differ across time periods ({tp_a} vs {tp_b}).",
                requires_human_review=True,
            )

        # Check population metadata
        pop_a = pat_a.metadata.get("population")
        pop_b = pat_b.metadata.get("population")
        if pop_a and pop_b and pop_a != pop_b:
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=True,
                classification="different_populations",
                explanation=f"Outcomes differ across populations ({pop_a} vs {pop_b}).",
                requires_human_review=True,
            )

        # Check evidence completeness
        if (
            pat_a.lifecycle.verification_state != VerificationState.VERIFIED
            or pat_b.lifecycle.verification_state != VerificationState.VERIFIED
        ):
            return ContradictionAnalysis(
                pattern_a_id=pat_a.pattern_id,
                pattern_b_id=pat_b.pattern_id,
                is_contradiction=True,
                classification="incomplete_evidence",
                explanation="At least one pattern lacks independent verification; disagreement may reflect insufficient evidence.",
                requires_human_review=True,
            )

        return ContradictionAnalysis(
            pattern_a_id=pat_a.pattern_id,
            pattern_b_id=pat_b.pattern_id,
            is_contradiction=True,
            classification="true_contradiction",
            explanation=(
                f"Both patterns share structure, context, and verification, yet assert conflicting outcomes "
                f"({out_a} vs {out_b}). Both preserved for human review."
            ),
            requires_human_review=True,
        )

    def to_relationship(self, analysis: ContradictionAnalysis) -> PatternRelationship:
        rel_type = (
            RelationshipType.CONTEXT_VARIANT
            if analysis.classification == "valid_under_different_conditions"
            else RelationshipType.CONTRADICTS
        )
        return PatternRelationship(
            source_pattern_id=analysis.pattern_a_id,
            target_pattern_id=analysis.pattern_b_id,
            relationship_type=rel_type,
            strength=1.0,
            explanation=f"[{analysis.classification}] {analysis.explanation}",
        )
