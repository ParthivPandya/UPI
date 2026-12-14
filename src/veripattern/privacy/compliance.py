"""Non-certifying structured technical audit & governance evidence exporter (EU AI Act / GDPR documentation aid)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veripattern._version import __version__
from veripattern.core.models import EvaluationRecord, PatternDefinition
from veripattern.leakage import LeakageAuditReport
from veripattern.registry.experiments import ExperimentRecord


class ComplianceChecklistItem(BaseModel):
    """Single technical evidence control mapped to a governance documentation topic."""

    control_id: str
    framework_reference: str
    requirement_summary: str
    evidence_present: bool
    status: str  # evidenced | partial | missing
    artifacts_referenced: list[str] = Field(default_factory=list)
    notes: str = ""


class ComplianceEvidenceBundle(BaseModel):
    """
    Exportable technical audit package assembling VeriPattern provenance, validation, and privacy artifacts.
    IMPORTANT: Explicitly non-certifying—assists governance teams without granting regulatory certification.
    """

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    veripattern_version: str = __version__
    system_name: str
    disclaimer: str = (
        "NON-CERTIFYING TECHNICAL EVIDENCE BUNDLE: This report organizes empirical validation, "
        "leakage audit, and provenance artifacts produced by VeriPattern. It does NOT constitute "
        "legal advice or formal EU AI Act, GDPR, ISO/IEC 42001, or FDA regulatory certification."
    )
    items: list[ComplianceChecklistItem] = Field(default_factory=list)
    summary_stats: dict[str, Any] = Field(default_factory=dict)

    def to_json(self, path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_markdown(self, path: str | Path | None = None) -> str:
        lines = [
            f"# VeriPattern Technical Audit Evidence Bundle — {self.system_name}",
            "",
            f"> **{self.disclaimer}**",
            "",
            "| Control | Framework Mapping | Requirement | Status | Evidence Referenced |",
            "|---|---|---|---|---|",
        ]
        for item in self.items:
            refs = ", ".join(item.artifacts_referenced) if item.artifacts_referenced else "—"
            lines.append(
                f"| `{item.control_id}` | {item.framework_reference} | {item.requirement_summary} | **{item.status.upper()}** | {refs} |"
            )
        doc = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(doc, encoding="utf-8")
        return doc


def export_compliance_evidence_bundle(
    *,
    system_name: str,
    patterns: list[PatternDefinition] | None = None,
    evaluations: list[EvaluationRecord] | None = None,
    leakage_report: LeakageAuditReport | None = None,
    experiments: list[ExperimentRecord] | None = None,
    pii_redacted: bool | None = None,
) -> ComplianceEvidenceBundle:
    """Build a structured, non-certifying governance evidence export from observed VeriPattern artifacts."""
    pats = patterns or []
    evals = evaluations or []
    exps = experiments or []

    items = [
        ComplianceChecklistItem(
            control_id="VP-GOV-01",
            framework_reference="EU AI Act Art. 10 (Data Governance & Leakage Mitigation)",
            requirement_summary="Documented leakage diagnostics, train/test separation, and bias/overlap screening.",
            evidence_present=leakage_report is not None,
            status="evidenced" if (leakage_report and leakage_report.passed) else ("partial" if leakage_report else "missing"),
            artifacts_referenced=["LeakageAuditReport"] if leakage_report else [],
            notes=leakage_report.summary if leakage_report else "No LeakageAuditReport supplied.",
        ),
        ComplianceChecklistItem(
            control_id="VP-GOV-02",
            framework_reference="EU AI Act Art. 11 & W3C PROV-O (Technical Documentation & Provenance)",
            requirement_summary="Reproducible experiment environment, code hash, seed, and dataset lineage.",
            evidence_present=len(exps) > 0,
            status="evidenced" if exps else "missing",
            artifacts_referenced=[e.experiment_id for e in exps[:5]],
            notes=f"{len(exps)} ExperimentRecord(s) with package versions & code SHA-256 captured." if exps else "No ExperimentRecord logged.",
        ),
        ComplianceChecklistItem(
            control_id="VP-GOV-03",
            framework_reference="EU AI Act Art. 15 (Accuracy, Robustness & Independent Validation)",
            requirement_summary="Independent cohort replication, FDR multiple-testing gates, and causal-claim separation.",
            evidence_present=len(evals) > 0,
            status=(
                "evidenced"
                if any(e.replication_status == "INDEPENDENCE_VERIFIED" for e in evals)
                else ("partial" if evals else "missing")
            ),
            artifacts_referenced=[e.evaluation_id for e in evals[:5]],
            notes=f"{sum(1 for e in evals if e.replication_status == 'INDEPENDENCE_VERIFIED')}/{len(evals)} evaluations verified independent.",
        ),
        ComplianceChecklistItem(
            control_id="VP-GOV-04",
            framework_reference="EU AI Act Art. 13 & 14 (Transparency & Human Oversight)",
            requirement_summary="Known limitations, applicability constraints, and human-readable explanations preserved alongside discoveries.",
            evidence_present=any(bool(p.evidence.known_limitations or p.context.exclusions) for p in pats),
            status="evidenced" if pats and any(p.evidence.known_limitations for p in pats) else ("partial" if pats else "missing"),
            artifacts_referenced=[p.pattern_id for p in pats[:5]],
            notes="PatternDefinitions track applicability preconditions and explicit exclusions.",
        ),
        ComplianceChecklistItem(
            control_id="VP-GOV-05",
            framework_reference="GDPR Art. 5 & 25 (Data Minimization & Pseudonymization)",
            requirement_summary="Secret/PII scanning, stripped row fingerprints on public packs, and optional keyed HMAC overlap.",
            evidence_present=pii_redacted is True,
            status="evidenced" if pii_redacted is True else "partial",
            artifacts_referenced=["PrivacyPolicy", "FingerprintKeyring"],
            notes="Verified redaction/keyed-HMAC posture must be configured per ingestion run.",
        ),
    ]
    return ComplianceEvidenceBundle(
        system_name=system_name,
        items=items,
        summary_stats={
            "pattern_count": len(pats),
            "evaluation_count": len(evals),
            "experiment_count": len(exps),
            "evidenced_controls": sum(1 for i in items if i.status == "evidenced"),
            "total_controls": len(items),
        },
    )
