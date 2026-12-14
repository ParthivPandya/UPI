"""Pattern Quality and Reproducibility Scorecard."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import EvaluationRecord, EvidenceBundle, EvidencePolarity, PatternDefinition


class PatternScorecard(BaseModel):
    """Transparent evidence, replication, negative-result, and transfer scorecard for a pattern."""

    pattern_id: str
    name: str
    version: str
    verification_state: str
    evidence_classification: str
    unique_datasets: int
    unique_dataset_hashes: int
    independent_replications: int
    positive_evidence_count: int
    negative_evidence_count: int
    boundary_evidence_count: int
    contradictory_evidence_count: int
    latest_raw_p_value: float | None = None
    latest_adjusted_p_value: float | None = None
    latest_effect_size: float | None = None
    confidence_dimensions: dict[str, Any] = Field(default_factory=dict)
    failed_gates: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)


def build_scorecard(
    pattern: PatternDefinition,
    evidences: list[EvidenceBundle],
    evaluations: list[EvaluationRecord],
) -> PatternScorecard:
    latest_eval = evaluations[-1] if evaluations else None
    unique_ds = set(pattern.evidence.dataset_refs) | {e.dataset_id for e in evidences}
    unique_hashes = {h for h in pattern.evidence.dataset_hashes if h} | {
        e.dataset_hash for e in evidences if e.dataset_hash
    }
    indep_ev_ds = {e.dataset_id for e in evidences if e.is_independent_replication}
    indep_eval_ds = {
        ev.dataset_id for ev in evaluations if ev.replication_status in ("verified_independent", "INDEPENDENCE_VERIFIED")
    }
    indep_cnt = max(pattern.evidence.independent_replications, len(indep_ev_ds | indep_eval_ds))

    return PatternScorecard(
        pattern_id=pattern.pattern_id,
        name=pattern.name,
        version=pattern.version,
        verification_state=pattern.lifecycle.verification_state.value,
        evidence_classification=pattern.outcomes.evidence_classification.value,
        unique_datasets=len(unique_ds),
        unique_dataset_hashes=len(unique_hashes),
        independent_replications=indep_cnt,
        positive_evidence_count=sum(1 for e in evidences if e.polarity == EvidencePolarity.POSITIVE),
        negative_evidence_count=sum(1 for e in evidences if e.polarity == EvidencePolarity.NEGATIVE),
        boundary_evidence_count=sum(1 for e in evidences if e.polarity == EvidencePolarity.BOUNDARY),
        contradictory_evidence_count=sum(1 for e in evidences if e.polarity == EvidencePolarity.CONTRADICTORY),
        latest_raw_p_value=latest_eval.metrics.get("raw_p_value") if latest_eval else None,
        latest_adjusted_p_value=latest_eval.metrics.get("adjusted_p_value") if latest_eval else None,
        latest_effect_size=latest_eval.metrics.get("effect_size") if latest_eval else None,
        confidence_dimensions=pattern.confidence.model_dump(mode="json"),
        failed_gates=latest_eval.failed_gates if latest_eval else [],
        known_limitations=pattern.context.known_limitations + pattern.evidence.known_limitations,
    )
