"""Leakage detection and auditing utilities for tabular and time-series ML workflows."""

from veripattern.leakage.auditor import (
    LeakageAuditor,
    LeakageAuditReport,
    LeakageCheckResult,
    audit_leakage,
)

__all__ = [
    "LeakageAuditReport",
    "LeakageAuditor",
    "LeakageCheckResult",
    "audit_leakage",
]
