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


_UNSAFE_CODE_KEYS = frozenset(
    {"python_code", "executable_code", "pickle_b64", "__reduce__", "eval_expr", "source_exec"}
)
_UNSAFE_CODE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("unsafe_pickle_or_reduce", re.compile(r"(__reduce__|pickle\.loads\(|marshal\.loads\()")),
    ("unsafe_dynamic_exec", re.compile(r"\b(eval|exec|__import__)\(")),
    ("unsafe_subprocess", re.compile(r"\bsubprocess\.(Popen|run|call)\(")),
]


def scan_for_executable_code(pack_payload: dict[str, Any]) -> list[str]:
    """Detect disallowed embedded executable Python code or unsafe serialization payloads inside Pattern Packs."""
    findings: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k) in _UNSAFE_CODE_KEYS and v:
                    findings.append(f"disallowed_executable_key:{path}.{k}")
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, str):
            for cname, cpat in _UNSAFE_CODE_PATTERNS:
                if cpat.search(obj):
                    findings.append(f"{cname}:{path}")

    # Inspect pack manifest, metadata, relationships, and pattern detector bindings
    _walk(pack_payload.get("detector_manifest", {}), "detector_manifest")
    for idx, p in enumerate(pack_payload.get("patterns", [])):
        if isinstance(p, dict):
            _walk(p.get("representations", {}), f"patterns[{idx}].representations")
            _walk(p.get("metadata", {}), f"patterns[{idx}].metadata")
    return sorted(set(findings))


def inspect_full_pack_payload(
    pack_dump: dict[str, Any],
    *,
    policy: PrivacyPolicy | None = None,
    is_public: bool = True,
) -> tuple[dict[str, Any], PrivacyScanResult]:
    """Sanitize and privacy/safety-scan an ENTIRE serialized PatternPack (patterns + top-level metadata)."""
    pol = policy or PrivacyPolicy()
    pack_copy = json.loads(json.dumps(pack_dump))
    cleaned_pats, pat_scan = inspect_and_sanitize_pack_payload(
        pack_copy.get("patterns", []),
        policy=pol,
        is_public=is_public,
    )
    pack_copy["patterns"] = cleaned_pats
    stripped = list(pat_scan.stripped_fields)

    if is_public and pol.strip_row_fingerprints_on_public_pack:
        for pat in pack_copy.get("patterns", []):
            ev = pat.get("evidence")
            if isinstance(ev, dict) and (ev.get("fingerprint_key_id", "none") != "none" or ev.get("fingerprint_key_scope", "none") != "none"):
                ev["fingerprint_key_id"] = "none"
                ev["fingerprint_key_scope"] = "stripped_for_public_pack"
                if "evidence.fingerprint_key_metadata" not in stripped:
                    stripped.append("evidence.fingerprint_key_metadata")

    findings = list(pat_scan.findings)
    top_level_meta = {
        k: v
        for k, v in pack_copy.items()
        if k not in ("patterns", "content_sha256", "signature")
    }
    for hit in scan_text_for_sensitive_data(json.dumps(top_level_meta, sort_keys=True)):
        if hit not in findings:
            findings.append(hit)
    for code_hit in scan_for_executable_code(pack_copy):
        if code_hit not in findings:
            findings.append(code_hit)

    passed = not (pol.block_secret_exports and findings)
    return pack_copy, PrivacyScanResult(passed=passed, findings=sorted(findings), stripped_fields=stripped)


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
                ev["fingerprint_key_id"] = "none"
                ev["fingerprint_key_scope"] = "stripped_for_public_pack"
                if "evidence.row_fingerprints" not in stripped:
                    stripped.append("evidence.row_fingerprints")
        serialized = json.dumps(pat_copy, sort_keys=True)
        for hit in scan_text_for_sensitive_data(serialized):
            if hit not in findings:
                findings.append(hit)
        cleaned.append(pat_copy)

    passed = not (pol.block_secret_exports and findings)
    return cleaned, PrivacyScanResult(passed=passed, findings=sorted(findings), stripped_fields=stripped)
