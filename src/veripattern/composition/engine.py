"""Pattern Composition Engine supporting sequential, parallel, logical, and conditional Pattern Grammar."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import (
    ContextSpec,
    DiscoveryState,
    PatternDefinition,
    PatternFamily,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
    new_pattern_id,
)


def parse_pattern_grammar(expr: str) -> dict[str, Any]:
    """
    Parse a UPI Pattern Grammar expression:
      - Sequential:  A -> B -> C
      - Parallel:    A & B
      - Alternative: A | B
      - Conditional: A when <cond> -> B
      - Repeated:    A* or A+
      - Grouped:     (A & B) -> C
    """
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1].strip()
    if "->" in expr:
        parts = [p.strip() for p in expr.split("->") if p.strip()]
        steps = []
        for p in parts:
            m = re.match(r"^(.+?)\s+when\s+(.+)$", p, flags=re.IGNORECASE)
            if m:
                pat_tok, cond = m.group(1).strip(), m.group(2).strip()
            else:
                pat_tok, cond = p, None
            rep = "+" if pat_tok.endswith("+") else ("*" if pat_tok.endswith("*") else None)
            clean_tok = pat_tok.rstrip("*+").strip()
            steps.append({"pattern": clean_tok, "condition": cond, "repeat": rep})
        return {"operator": "sequential", "steps": steps}
    if "&" in expr:
        parts = [p.strip() for p in expr.split("&") if p.strip()]
        return {"operator": "parallel_and", "steps": [{"pattern": p.rstrip("*+"), "condition": None, "repeat": None} for p in parts]}
    if "|" in expr:
        parts = [p.strip() for p in expr.split("|") if p.strip()]
        return {"operator": "alternative_or", "steps": [{"pattern": p.rstrip("*+"), "condition": None, "repeat": None} for p in parts]}
    rep = "+" if expr.endswith("+") else ("*" if expr.endswith("*") else None)
    return {"operator": "atomic", "steps": [{"pattern": expr.rstrip("*+"), "condition": None, "repeat": rep}]}


class CompositionResult(BaseModel):
    """Result of composing patterns into a higher-order pattern with assumption checks."""

    composed_pattern: PatternDefinition
    grammar_ast: dict[str, Any]
    order_matters: bool
    evidence_supported: bool
    warnings: list[str] = Field(default_factory=list)


class PatternCompositionEngine:
    """Composes individual patterns into higher-order patterns and checks assumptions."""

    def compose(
        self,
        patterns: list[PatternDefinition],
        *,
        grammar: str | None = None,
        name: str | None = None,
        order_support_ratio: float | None = None,
    ) -> CompositionResult:
        if len(patterns) < 2:
            raise ValueError("Composition requires at least 2 patterns.")

        expr = grammar or " -> ".join(p.pattern_id for p in patterns)
        ast_dict = parse_pattern_grammar(expr)
        op = ast_dict["operator"]
        order_matters = op == "sequential"

        warnings: list[str] = []
        unverified = [p.pattern_id for p in patterns if p.lifecycle.verification_state != VerificationState.VERIFIED]
        if unverified:
            warnings.append(
                f"Component patterns not yet VERIFIED ({', '.join(unverified)}); "
                "composed pattern inherits PROVISIONAL/UNVERIFIED status."
            )

        domains = {p.context.domain for p in patterns}
        if len(domains) > 1:
            warnings.append(f"Cross-domain composition ({', '.join(sorted(domains))}); validate joint applicability.")

        evidence_supported = order_support_ratio is not None and order_support_ratio >= 0.5 and not unverified
        if order_support_ratio is None:
            warnings.append("No joint sequence/co-occurrence evidence provided yet; composition is structural hypothesis only.")

        pat_id = new_pattern_id("VP-COMP")
        composed = PatternDefinition(
            pattern_id=pat_id,
            name=name or f"Composed ({op}): {' '.join(p.pattern_id for p in patterns)}",
            description=f"Higher-order {op} composition defined by grammar '{expr}'.",
            pattern_family=PatternFamily.COMPOSED,
            pattern_type=f"composed_{op}",
            related_pattern_ids=[p.pattern_id for p in patterns],
            algorithm_id="veripattern.composition.v1",
            structure=StructureSpec(
                abstract_structure=expr,
                sequences=[[p.pattern_id for p in patterns]] if order_matters else [],
                hierarchy={"operator": op, "components": [p.pattern_id for p in patterns]},
                constraints=[s["condition"] for s in ast_dict["steps"] if s["condition"]],
            ),
            context=ContextSpec(
                domain=patterns[0].context.domain if len(domains) == 1 else "cross_domain",
                modality=patterns[0].context.modality,
                applicability_conditions=sorted({c for p in patterns for c in p.context.applicability_conditions}),
                known_limitations=warnings,
            ),
            representations=RepresentationBundle(
                symbolic={"grammar": expr, "ast": ast_dict},
                numerical_features={"component_count": float(len(patterns))},
            ),
            lifecycle=patterns[0].lifecycle.model_copy(
                update={
                    "discovery_state": DiscoveryState.CANDIDATE,
                    "verification_state": VerificationState.PRELIMINARY if evidence_supported else VerificationState.UNVERIFIED,
                }
            ),
            tags=["composed", op],
        )

        return CompositionResult(
            composed_pattern=composed,
            grammar_ast=ast_dict,
            order_matters=order_matters,
            evidence_supported=evidence_supported,
            warnings=warnings,
        )

    def compose_from_sequences(
        self,
        patterns: list[PatternDefinition],
        sequences: list[list[str]],
        *,
        grammar: str | None = None,
        name: str | None = None,
    ) -> CompositionResult:
        """Empirically verify sequential/parallel composition support from raw event sequences."""
        tokens = [p.structure.events[0] if p.structure.events else p.name for p in patterns]
        hits = 0
        for seq in sequences:
            pos = 0
            matched = True
            for tok in tokens:
                try:
                    idx = seq.index(tok, pos)
                    pos = idx + 1
                except ValueError:
                    matched = False
                    break
            if matched:
                hits += 1
        support = hits / max(1, len(sequences))
        return self.compose(patterns, grammar=grammar, name=name, order_support_ratio=round(support, 4))
