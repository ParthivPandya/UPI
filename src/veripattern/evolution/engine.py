"""Immutable Pattern Evolution Engine: update, split, merge, generalize, specialize, retire, revive."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from veripattern.core.models import (
    DiscoveryState,
    PatternDefinition,
    PatternRelationship,
    RelationshipType,
    VerificationState,
    new_pattern_id,
)
from veripattern.storage.base import StorageBackend


def _bump_minor(ver: str) -> str:
    parts = ver.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return "1.1.0"
    return f"{parts[0]}.{int(parts[1]) + 1}.0"


class PatternEvolutionEngine:
    """Performs reproducible evolution operations while preserving historical versions and provenance."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def update(self, pattern: PatternDefinition, rationale: str) -> PatternDefinition:
        pattern.version = _bump_minor(pattern.version)
        pattern.updated_at = datetime.now(UTC)
        pattern.lifecycle.version_history.append(pattern.version)
        pattern.lifecycle.evolution_history.append({"operation": "update", "version": pattern.version, "rationale": rationale})
        self.storage.save_pattern(pattern, operation="update", rationale=rationale)
        return pattern

    def split(
        self,
        parent: PatternDefinition,
        subtype_specs: list[dict[str, Any]],
        rationale: str = "Evidence supports distinct subtypes",
    ) -> list[PatternDefinition]:
        if len(subtype_specs) < 2:
            raise ValueError("Splitting requires at least 2 subtype specifications.")
        children: list[PatternDefinition] = []
        for idx, spec in enumerate(subtype_specs):
            child = parent.model_copy(deep=True)
            child.pattern_id = new_pattern_id("VP-PAT")
            child.parent_pattern_id = parent.pattern_id
            child.version = "1.0.0"
            child.name = spec.get("name", f"{parent.name} (subtype {idx + 1})")
            child.description = spec.get("description", parent.description)
            if "applicability_conditions" in spec:
                child.context.applicability_conditions = list(spec["applicability_conditions"])
            child.lifecycle.discovery_state = DiscoveryState.REFINED
            child.lifecycle.verification_state = VerificationState.PRELIMINARY
            child.lifecycle.evolution_history.append(
                {"operation": "split_child", "parent": parent.pattern_id, "rationale": rationale}
            )
            self.storage.save_pattern(child, operation="split", rationale=rationale)
            self.storage.add_relationship(
                PatternRelationship(
                    source_pattern_id=parent.pattern_id,
                    target_pattern_id=child.pattern_id,
                    relationship_type=RelationshipType.SPLIT_INTO,
                    explanation=rationale,
                )
            )
            children.append(child)

        parent.lifecycle.discovery_state = DiscoveryState.SPLIT
        parent.lifecycle.deprecated = True
        parent.lifecycle.deprecation_reason = f"Split into {[c.pattern_id for c in children]}"
        self.storage.save_pattern(parent, operation="split", rationale=rationale)
        return children

    def merge(
        self,
        patterns: list[PatternDefinition],
        *,
        merged_name: str,
        rationale: str = "Compatible structure and applicability",
    ) -> PatternDefinition:
        if len(patterns) < 2:
            raise ValueError("Merging requires at least 2 patterns.")
        base = patterns[0].model_copy(deep=True)
        base.pattern_id = new_pattern_id("VP-PAT")
        base.name = merged_name
        base.version = "1.0.0"
        base.related_pattern_ids = [p.pattern_id for p in patterns]
        base.context.applicability_conditions = sorted(
            {c for p in patterns for c in p.context.applicability_conditions}
        )
        base.evidence.dataset_refs = sorted({d for p in patterns for d in p.evidence.dataset_refs})
        base.lifecycle.discovery_state = DiscoveryState.MERGED
        base.lifecycle.verification_state = VerificationState.PRELIMINARY
        base.lifecycle.evolution_history.append(
            {"operation": "merge", "sources": [p.pattern_id for p in patterns], "rationale": rationale}
        )
        self.storage.save_pattern(base, operation="merge", rationale=rationale)

        for p in patterns:
            self.storage.add_relationship(
                PatternRelationship(
                    source_pattern_id=p.pattern_id,
                    target_pattern_id=base.pattern_id,
                    relationship_type=RelationshipType.MERGED_INTO,
                    explanation=rationale,
                )
            )
        return base

    def specialize(self, parent: PatternDefinition, target_domain: str, preconditions: list[str]) -> PatternDefinition:
        child = parent.model_copy(deep=True)
        child.pattern_id = new_pattern_id("VP-PAT")
        child.parent_pattern_id = parent.pattern_id
        child.version = "1.0.0"
        child.name = f"{parent.name} [{target_domain}]"
        child.context.domain = target_domain
        child.context.preconditions = sorted(set(child.context.preconditions + preconditions))
        child.lifecycle.verification_state = VerificationState.UNVERIFIED
        self.storage.save_pattern(child, operation="specialize", rationale=f"Specialized for {target_domain}")
        self.storage.add_relationship(
            PatternRelationship(
                source_pattern_id=child.pattern_id,
                target_pattern_id=parent.pattern_id,
                relationship_type=RelationshipType.SPECIALIZES,
                explanation=f"Specialized for domain '{target_domain}'",
            )
        )
        return child

    def generalize(self, patterns: list[PatternDefinition], name: str) -> PatternDefinition:
        gen = patterns[0].model_copy(deep=True)
        gen.pattern_id = new_pattern_id("VP-PAT")
        gen.name = name
        gen.version = "1.0.0"
        gen.context.domain = "general"
        gen.related_pattern_ids = [p.pattern_id for p in patterns]
        gen.lifecycle.verification_state = VerificationState.UNVERIFIED
        self.storage.save_pattern(gen, operation="generalize", rationale="Cross-pattern generalization")
        for p in patterns:
            self.storage.add_relationship(
                PatternRelationship(
                    source_pattern_id=gen.pattern_id,
                    target_pattern_id=p.pattern_id,
                    relationship_type=RelationshipType.GENERALIZES,
                    explanation="Generalized common structure",
                )
            )
        return gen

    def retire(self, pattern: PatternDefinition, reason: str) -> PatternDefinition:
        pattern.version = _bump_minor(pattern.version)
        pattern.lifecycle.verification_state = VerificationState.RETIRED
        pattern.lifecycle.deprecated = True
        pattern.lifecycle.deprecation_reason = reason
        pattern.lifecycle.evolution_history.append({"operation": "retire", "reason": reason})
        self.storage.save_pattern(pattern, operation="retire", rationale=reason)
        return pattern

    def revive(self, pattern: PatternDefinition, reason: str) -> PatternDefinition:
        pattern.version = _bump_minor(pattern.version)
        pattern.lifecycle.deprecated = False
        pattern.lifecycle.deprecation_reason = None
        pattern.lifecycle.verification_state = VerificationState.PRELIMINARY
        pattern.lifecycle.evolution_history.append({"operation": "revive", "reason": reason})
        self.storage.save_pattern(pattern, operation="revive", rationale=reason)
        return pattern
