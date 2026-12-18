"""SARIF v2.1.0 exporter for GitHub Code Scanning and CI security/leakage integrations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from veripattern._version import __version__
from veripattern.leakage.taxonomy import LEAKAGE_TAXONOMY

_SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"


def _extract_leakage_report(report: Any) -> dict[str, Any]:
    data = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    if "leakage_report" in data and isinstance(data["leakage_report"], dict):
        return data["leakage_report"]
    return data


def export_sarif(
    report: Any,
    output_path: str | Path | None = None,
    *,
    artifact_uri: str = "dataset",
    include_not_evaluated: bool = False,
) -> dict[str, Any]:
    """
    Convert a LeakageAuditReport, AuditSuiteReport, FirewallDecision, or AnalysisReport
    into a valid SARIF v2.1.0 payload compatible with GitHub Code Scanning.
    """
    lr = _extract_leakage_report(report)
    checks = lr.get("checks", [])

    rules: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    results: list[dict[str, Any]] = []

    for chk in checks:
        chk_id = str(chk.get("check_id", "unknown"))
        rule_id = f"VERIPATTERN.{chk_id}"
        tax_id = str(chk.get("taxonomy_id", "L1"))
        tax = LEAKAGE_TAXONOMY.get(tax_id)
        if rule_id not in seen_rules:
            seen_rules.add(rule_id)
            rules.append(
                {
                    "id": rule_id,
                    "name": str(chk.get("name", chk_id)).replace(" ", ""),
                    "shortDescription": {"text": str(chk.get("name", chk_id))},
                    "fullDescription": {"text": tax.description if tax else str(chk.get("plain_language_explanation", ""))},
                    "help": {
                        "text": str(chk.get("remediation") or "Review leakage evidence and enforce fold-isolated validation.")
                    },
                    "properties": {
                        "tags": ["ml-leakage", tax_id, str(chk.get("taxonomy_category", ""))],
                    },
                }
            )

        status = str(chk.get("status", "pass"))
        if status == "pass":
            continue
        if status == "not_evaluated" and not include_not_evaluated:
            continue

        level = "error" if status == "fail" else ("warning" if status == "warn" else "note")
        msg = str(chk.get("plain_language_explanation", chk_id))
        remed = str(chk.get("remediation", ""))
        if remed:
            msg = f"{msg} Remediation: {remed}"

        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "taxonomy_id": tax_id,
                    "taxonomy_category": chk.get("taxonomy_category"),
                    "severity": chk.get("severity"),
                    "status": status,
                    "evidence": chk.get("evidence", {}),
                },
            }
        )

    sarif_doc: dict[str, Any] = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "VeriPattern",
                        "version": __version__,
                        "informationUri": "https://parthivpandya.github.io/VeriPattern/",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }

    if output_path is not None:
        Path(output_path).write_text(json.dumps(sarif_doc, indent=2, default=str), encoding="utf-8")
    return sarif_doc
