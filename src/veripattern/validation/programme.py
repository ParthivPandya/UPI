"""Independent Community Replication Programme state machine & failed-replication preservation."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ReplicationSubmissionStage(str, Enum):
    SUBMISSION = "submission"
    AUTOMATED_VALIDATION = "automated_validation"
    PROVENANCE_CHECK = "provenance_check"
    INDEPENDENT_REVIEW = "independent_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class ReplicationSubmission(BaseModel):
    """Structured external replication submission preserving BOTH reproducing and contradicting findings."""

    submission_id: str
    original_experiment_id: str
    pattern_id: str
    replication_dataset_id: str
    replication_author: str
    evaluation_methodology: str
    evidence_bundle_path: str
    is_independent: bool
    reproduces_original: bool
    contradicts_original: bool = False
    limitations_noted: list[str] = Field(default_factory=list)
    metrics_observed: dict[str, float] = Field(default_factory=dict)
    stage: ReplicationSubmissionStage = ReplicationSubmissionStage.SUBMISSION
    review_notes: list[str] = Field(default_factory=list)
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ReplicationProgrammeRegistry:
    """Manages community replication lifecycle without hiding negative or failed replications."""

    def __init__(self) -> None:
        self._submissions: dict[str, ReplicationSubmission] = {}

    def submit(self, sub: ReplicationSubmission) -> ReplicationSubmission:
        sub.stage = ReplicationSubmissionStage.SUBMISSION
        sub.review_notes.append("Received external replication submission.")
        self._submissions[sub.submission_id] = sub
        return sub

    def run_automated_validation(self, submission_id: str, *, integrity_ok: bool, complete: bool) -> ReplicationSubmission:
        sub = self._get(submission_id)
        if not (integrity_ok and complete):
            sub.stage = ReplicationSubmissionStage.REJECTED
            sub.review_notes.append("Automated bundle integrity/completeness check failed.")
            return sub
        sub.stage = ReplicationSubmissionStage.AUTOMATED_VALIDATION
        sub.review_notes.append("Automated evidence bundle integrity and schema verified.")
        return sub

    def check_provenance(self, submission_id: str, *, provenance_verified: bool, note: str = "") -> ReplicationSubmission:
        sub = self._get(submission_id)
        if not provenance_verified or not sub.is_independent:
            sub.stage = ReplicationSubmissionStage.REJECTED
            sub.review_notes.append(note or "Provenance or independence check failed.")
            return sub
        sub.stage = ReplicationSubmissionStage.PROVENANCE_CHECK
        sub.review_notes.append(note or "Independent provenance and dataset disjointness verified.")
        return sub

    def record_independent_review(
        self,
        submission_id: str,
        *,
        reviewer_id: str,
        decision: str,
        note: str = "",
    ) -> ReplicationSubmission:
        sub = self._get(submission_id)
        if sub.stage not in (
            ReplicationSubmissionStage.PROVENANCE_CHECK,
            ReplicationSubmissionStage.INDEPENDENT_REVIEW,
        ):
            raise ValueError(f"Submission must pass PROVENANCE_CHECK before final review (stage={sub.stage.value}).")
        sub.stage = ReplicationSubmissionStage.INDEPENDENT_REVIEW
        sub.review_notes.append(f"Reviewed by {reviewer_id}: {note}")
        if decision.lower() == "approved":
            sub.stage = ReplicationSubmissionStage.APPROVED
        elif decision.lower() == "rejected":
            sub.stage = ReplicationSubmissionStage.REJECTED
        else:
            raise ValueError("decision must be 'approved' or 'rejected'")
        return sub

    def list_replications(self, pattern_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return ALL approved submissions partitioned transparently into reproducing vs failed/contradictory."""
        reproduced: list[dict[str, Any]] = []
        failed_or_contradicted: list[dict[str, Any]] = []
        for sub in self._submissions.values():
            if pattern_id is not None and sub.pattern_id != pattern_id:
                continue
            item = sub.model_dump(mode="json")
            if sub.reproduces_original and not sub.contradicts_original and sub.stage == ReplicationSubmissionStage.APPROVED:
                reproduced.append(item)
            else:
                # Explicitly surface failed & contradicting replications regardless of approval!
                failed_or_contradicted.append(item)
        return {
            "reproduced": reproduced,
            "failed_or_contradicted": failed_or_contradicted,
        }

    def _get(self, submission_id: str) -> ReplicationSubmission:
        if submission_id not in self._submissions:
            raise KeyError(f"Submission '{submission_id}' not found.")
        return self._submissions[submission_id]
