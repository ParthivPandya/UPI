"""Multi-strategy pattern matching engine distinguishing similarity from applicability."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import PatternDefinition, VerificationState
from veripattern.dna.engine import PatternDNAEngine
from veripattern.dna.models import DNAComparisonResult


class MatchResult(BaseModel):
    """Explainable match result—never treated as automatic proof of applicability."""

    pattern: PatternDefinition
    strategy: str
    score: float
    classification: str  # equivalent, similar, contextually_applicable, related, non_transferable, contradictory
    dna_comparison: DNAComparisonResult | None = None
    applicable: bool = False
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class HybridMatchingEngine:
    """Supports exact, structural, temporal, sequence, graph, semantic, feature, context, and hybrid matching."""

    STRATEGY_WEIGHTS: dict[str, dict[str, float]] = {
        "exact": {"structural": 2.0, "statistical": 2.0, "context": 2.0, "outcome": 2.0},
        "structural": {"structural": 3.0, "relational": 2.0, "context": 0.5},
        "temporal": {"temporal": 3.0, "statistical": 1.0, "context": 0.5},
        "sequence": {"structural": 2.0, "temporal": 2.0, "context": 0.5},
        "graph": {"relational": 3.0, "structural": 2.0},
        "semantic": {"semantic": 3.0, "context": 1.0},
        "feature": {"statistical": 3.0, "outcome": 1.0},
        "context": {"context": 3.0, "modality": 2.0},
        "hybrid": {
            "structural": 1.5,
            "temporal": 1.5,
            "statistical": 1.5,
            "relational": 1.2,
            "semantic": 1.2,
            "context": 1.0,
            "outcome": 1.0,
            "modality": 0.8,
        },
    }

    def __init__(self, dna_engine: PatternDNAEngine | None = None) -> None:
        self.dna_engine = dna_engine or PatternDNAEngine()

    def search(
        self,
        query_pattern: PatternDefinition,
        candidates: list[PatternDefinition],
        *,
        strategy: str = "hybrid",
        top_k: int = 10,
        min_score: float = 0.2,
    ) -> list[MatchResult]:
        weights = self.STRATEGY_WEIGHTS.get(strategy, self.STRATEGY_WEIGHTS["hybrid"])
        q_dna = self.dna_engine.generate(query_pattern)
        results: list[MatchResult] = []

        for cand in candidates:
            if cand.pattern_id == query_pattern.pattern_id:
                continue
            c_dna = self.dna_engine.generate(cand)
            comp = self.dna_engine.compare(q_dna, c_dna, domain_weights=weights)
            score = comp.composite_score or 0.0
            if score < min_score:
                continue

            classification, applicable, reasons, warnings = self._classify_match(query_pattern, cand, comp, score)
            results.append(
                MatchResult(
                    pattern=cand,
                    strategy=strategy,
                    score=round(score, 4),
                    classification=classification,
                    dna_comparison=comp,
                    applicable=applicable,
                    reasons=reasons,
                    warnings=warnings,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    @staticmethod
    def _classify_match(
        query: PatternDefinition,
        cand: PatternDefinition,
        comp: DNAComparisonResult,
        score: float,
    ) -> tuple[str, bool, list[str], list[str]]:
        reasons: list[str] = []
        warnings: list[str] = []

        same_domain = query.context.domain == cand.context.domain
        same_modality = query.context.modality == cand.context.modality

        if not same_domain:
            warnings.append(f"Cross-domain match ({query.context.domain} vs {cand.context.domain}); requires transfer validation.")
        if not same_modality:
            warnings.append(f"Cross-modality match ({query.context.modality.value} vs {cand.context.modality.value}).")
        if cand.lifecycle.verification_state != VerificationState.VERIFIED:
            warnings.append(f"Candidate pattern is {cand.lifecycle.verification_state.value}, not VERIFIED.")

        # Check outcome contradiction
        if (
            query.outcomes.observed_outcome is not None
            and cand.outcomes.observed_outcome is not None
            and str(query.outcomes.observed_outcome) != str(cand.outcomes.observed_outcome)
            and score >= 0.65
        ):
            reasons.append("High structural/context similarity but different observed outcomes.")
            return "contradictory", False, reasons, warnings

        if score >= 0.9 and same_domain and same_modality:
            reasons.append("Near-identical DNA across structure, context, and modality.")
            return "equivalent", cand.lifecycle.verification_state == VerificationState.VERIFIED, reasons, warnings

        if same_domain and same_modality and score >= 0.65:
            reasons.append(f"Matched on {', '.join(comp.matching_dimensions)}.")
            return "contextually_applicable", True, reasons, warnings

        if score >= 0.55 and not same_domain:
            reasons.append("Structural resemblance across different domains; transferability unverified.")
            return "non_transferable", False, reasons, warnings

        reasons.append(f"Partial similarity ({score:.2f}).")
        return "similar", False, reasons, warnings

    def match_observation(
        self,
        observation: dict[str, Any],
        patterns: list[PatternDefinition],
        *,
        domain: str = "general",
    ) -> list[MatchResult]:
        """Match a raw observation dict against registered patterns."""
        from veripattern.core.models import ContextSpec, PatternFamily, RepresentationBundle, StructureSpec

        obs_attrs = list(observation.keys())
        num_feats = {k: float(v) for k, v in observation.items() if isinstance(v, (int, float))}
        pseudo = PatternDefinition(
            pattern_id="QUERY-OBS",
            name="Observation Query",
            pattern_family=PatternFamily.STATISTICAL,
            pattern_type="observation_query",
            structure=StructureSpec(attributes=obs_attrs),
            context=ContextSpec(domain=domain),
            representations=RepresentationBundle(numerical_features=num_feats or None),
        )
        return self.search(pseudo, patterns, strategy="hybrid", min_score=0.15)
