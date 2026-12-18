"""Configuration and audited rule suppression loader (`veripattern.toml`)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SuppressionRule(BaseModel):
    """Explicit, auditable check suppression entry requiring rationale."""

    check_id: str
    reason: str
    expires: str | None = None


class AuditThresholdsConfig(BaseModel):
    """Configurable thresholds loaded from `veripattern.toml` `[audit]` / `[thresholds]`."""

    target_corr_threshold: float = 0.995
    target_warn_threshold: float = 0.96
    stump_auc_fail_threshold: float = 0.99
    stump_auc_warn_threshold: float = 0.94
    tree_r2_fail_threshold: float = 0.985
    tree_r2_warn_threshold: float = 0.88
    duplicate_warn_threshold: float = 0.05
    duplicate_fail_threshold: float = 0.25
    adversarial_auc_warn_threshold: float = 0.70
    adversarial_auc_fail_threshold: float = 0.88
    holdout_reuse_warn_limit: int = 2
    holdout_reuse_fail_limit: int = 5
    require_complete_coverage: bool = False
    n_jobs: int = -1


class VeriPatternConfig(BaseModel):
    """Project-level `veripattern.toml` configuration with auditable suppressions."""

    source_path: str | None = None
    thresholds: AuditThresholdsConfig = Field(default_factory=AuditThresholdsConfig)
    suppressions: list[SuppressionRule] = Field(default_factory=list)


def load_veripattern_config(config_path: str | Path | None = None) -> VeriPatternConfig:
    """
    Load `veripattern.toml` from explicit path or current working directory if present.
    Returns safe calibrated defaults when no config file exists.
    """
    candidate: Path | None = None
    if config_path is not None:
        candidate = Path(config_path)
        if not candidate.exists():
            raise FileNotFoundError(f"VeriPattern config file not found: {candidate}")
    else:
        cwd_cfg = Path.cwd() / "veripattern.toml"
        if cwd_cfg.exists():
            candidate = cwd_cfg

    if candidate is None:
        return VeriPatternConfig()

    raw: dict[str, Any] = tomllib.loads(candidate.read_text(encoding="utf-8"))
    th_raw: dict[str, Any] = {}
    if isinstance(raw.get("audit"), dict):
        th_raw.update(raw["audit"])
    if isinstance(raw.get("thresholds"), dict):
        th_raw.update(raw["thresholds"])

    sup_list: list[SuppressionRule] = []
    raw_sups = raw.get("suppressions", [])
    if isinstance(raw_sups, dict):
        for chk_id, meta in raw_sups.items():
            reason = str(meta.get("reason", "")) if isinstance(meta, dict) else str(meta)
            expires = str(meta["expires"]) if isinstance(meta, dict) and meta.get("expires") else None
            sup_list.append(SuppressionRule(check_id=str(chk_id), reason=reason or "suppressed_in_config", expires=expires))
    elif isinstance(raw_sups, list):
        for entry in raw_sups:
            if isinstance(entry, dict) and entry.get("check_id"):
                sup_list.append(
                    SuppressionRule(
                        check_id=str(entry["check_id"]),
                        reason=str(entry.get("reason") or "suppressed_in_config"),
                        expires=str(entry["expires"]) if entry.get("expires") else None,
                    )
                )

    return VeriPatternConfig(
        source_path=str(candidate),
        thresholds=AuditThresholdsConfig(**{k: v for k, v in th_raw.items() if k in AuditThresholdsConfig.model_fields}),
        suppressions=sup_list,
    )
