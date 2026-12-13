"""Privacy, secret/credential scanning, PII policy enforcement, and pack sanitization."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b")),
    ("api_secret_sk", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]


class PrivacyPolicy(BaseModel):
    """Configurable privacy and governance policy for ingestion and pack export."""

    redact_pii_by_default: bool = True
    block_secret_exports: bool = True
    strip_row_fingerprints_on_public_pack: bool = True
    retention_days: int = 365
    consent_scope: str = "research_and_validation"
    data_license: str = "Apache-2.0"


class PrivacyScanResult(BaseModel):
    """Outcome of scanning a payload/pack for secrets, credentials, or unredacted PII."""

    passed: bool
    findings: list[str] = Field(default_factory=list)
    stripped_fields: list[str] = Field(default_factory=list)


def scan_text_for_sensitive_data(text: str) -> list[str]:
    """Return sorted finding categories detected in text without returning raw secret values."""
    hits: set[str] = set()
    for name, pat in _SECRET_PATTERNS:
        if pat.search(text):
            hits.add(name)
    return sorted(hits)


def redact_sensitive_text(text: str) -> str:
    """Redact detected secrets and common PII patterns from free-form text."""
    out = text
    for name, pat in _SECRET_PATTERNS:
        out = pat.sub(f"[REDACTED_{name.upper()}]", out)
    return out


def inspect_and_sanitize_pack_payload(
    patterns_dump: list[dict[str, Any]],
    *,
    policy: PrivacyPolicy | None = None,
    is_public: bool = True,
) -> tuple[list[dict[str, Any]], PrivacyScanResult]:
    """Strip unkeyed/raw row fingerprints on public packs and check for accidental secret/PII leakage."""
    pol = policy or PrivacyPolicy()
    findings: list[str] = []
    stripped: list[str] = []
    cleaned: list[dict[str, Any]] = []

    for pat in patterns_dump:
        pat_copy = json.loads(json.dumps(pat))
        ev = pat_copy.get("evidence")
        if isinstance(ev, dict):
            fps = ev.get("row_fingerprints")
            if is_public and pol.strip_row_fingerprints_on_public_pack and fps:
                ev["row_fingerprints"] = []
                ev["fingerprint_method"] = "stripped_for_public_pack"
                if "evidence.row_fingerprints" not in stripped:
                    stripped.append("evidence.row_fingerprints")
        serialized = json.dumps(pat_copy, sort_keys=True)
        for hit in scan_text_for_sensitive_data(serialized):
            if hit not in findings:
                findings.append(hit)
        cleaned.append(pat_copy)

    passed = not (pol.block_secret_exports and findings)
    return cleaned, PrivacyScanResult(passed=passed, findings=sorted(findings), stripped_fields=stripped)
