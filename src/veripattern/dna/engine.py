"""Pattern DNA generator and multi-dimensional similarity engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from veripattern.core.models import PatternDefinition
from veripattern.core.serialization import canonical_json_hash
from veripattern.dna.models import DNAComparisonResult, PatternDNA, SignatureEntry


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _cosine(va: list[float], vb: list[float]) -> float | None:
    if not va or not vb or len(va) != len(vb):
        return None
    a = np.asarray(va, dtype=float)
    b = np.asarray(vb, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    # Map [-1, 1] -> [0, 1] for consistent similarity range
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))


class PatternDNAEngine:
    """Generates 8-dimension Pattern DNA and performs explainable comparisons."""

    DIMENSIONS = (
        "structural",
        "semantic",
        "temporal",
        "statistical",
        "relational",
        "context",
        "outcome",
        "modality",
    )

    def generate(self, pattern: PatternDefinition) -> PatternDNA:
        """Build typed PatternDNA from a PatternDefinition without discarding domain info."""
        st = pattern.structure
        rep = pattern.representations
        ctx = pattern.context
        out = pattern.outcomes

        # 1. Structural signature
        struct_tokens = sorted(
            set(
                st.entities
                + st.attributes
                + st.events
                + st.constraints
                + st.invariants
                + ([st.abstract_structure] if st.abstract_structure else [])
            )
        )
        for seq in st.sequences:
            struct_tokens.extend(f"seq:{s}" for s in seq)
        structural = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.structural.v1",
            config_hash=canonical_json_hash({"dim": "structural", "fields": ["tokens", "symbolic", "hierarchy"]}),
            present=bool(struct_tokens or rep.symbolic or rep.graph),
            fingerprint=canonical_json_hash(
                {"tokens": struct_tokens, "symbolic": rep.symbolic, "hierarchy": st.hierarchy}
            ),
            tokens=sorted(set(struct_tokens)),
            metadata={"has_symbolic": rep.symbolic is not None, "n_constraints": len(st.constraints)},
        )

        # 2. Semantic signature
        sem_tokens = sorted(
            set(
                pattern.tags
                + ([pattern.pattern_type] if pattern.pattern_type else [])
                + (list(rep.semantic.get("concepts", [])) if isinstance(rep.semantic, dict) else [])
                + (list(rep.semantic.get("keywords", [])) if isinstance(rep.semantic, dict) else [])
            )
        )
        sem_vec = [float(x) for x in rep.embedding] if rep.embedding else []
        semantic = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.semantic.v1",
            config_hash=canonical_json_hash({"dim": "semantic", "fields": ["tokens", "embedding"]}),
            present=bool(sem_tokens or sem_vec or rep.semantic),
            fingerprint=canonical_json_hash({"tokens": sem_tokens, "semantic": rep.semantic}),
            tokens=sem_tokens,
            numeric_vector=sem_vec,
        )

        # 3. Temporal signature
        temp_data = rep.temporal or {}
        temp_vec: list[float] = []
        if isinstance(temp_data.get("shape_vector"), list):
            temp_vec = [float(x) for x in temp_data["shape_vector"]]
        elif isinstance(temp_data.get("centroid"), list):
            temp_vec = [float(x) for x in temp_data["centroid"]]
        temp_tokens = [f"seq:{'>'.join(seq)}" for seq in st.sequences]
        if "period" in temp_data:
            temp_tokens.append(f"period:{temp_data['period']}")
        if "pattern_subtype" in temp_data:
            temp_tokens.append(f"subtype:{temp_data['pattern_subtype']}")
        temporal = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.temporal.v1",
            config_hash=canonical_json_hash({"dim": "temporal", "fields": ["shape_vector", "period", "sequences"]}),
            present=bool(temp_vec or temp_tokens or temp_data),
            fingerprint=canonical_json_hash({"temporal": temp_data, "sequences": st.sequences}),
            tokens=sorted(set(temp_tokens)),
            numeric_vector=temp_vec,
            metadata={"window_size": temp_data.get("window_size")},
        )

        # 4. Statistical signature with explicit named features (prevents false positional cosine match)
        num_feats = rep.numerical_features or {}
        stat_keys = sorted(num_feats.keys())
        named_stat = {k: float(num_feats[k]) for k in stat_keys if math.isfinite(float(num_feats[k]))}
        stat_vec = [named_stat[k] for k in stat_keys if k in named_stat]
        stat_tokens = [f"stat:{k}" for k in stat_keys]
        statistical = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.statistical.v1",
            config_hash=canonical_json_hash({"dim": "statistical", "fields": ["named_features", "assessments"]}),
            present=bool(stat_vec or pattern.evidence.statistical_assessments),
            fingerprint=canonical_json_hash(
                {"features": named_stat, "assessments": pattern.evidence.statistical_assessments}
            ),
            tokens=stat_tokens,
            numeric_vector=stat_vec,
            named_features=named_stat,
            metadata={"feature_names": stat_keys},
        )

        # 5. Relational signature
        rel_tokens: list[str] = []
        for r in st.relationships:
            src = r.get("source", "*")
            rel = r.get("relation", r.get("type", "rel"))
            tgt = r.get("target", "*")
            rel_tokens.append(f"{src}->{rel}->{tgt}")
        if isinstance(rep.graph, dict):
            for edge in rep.graph.get("edges", []):
                if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    rel_tokens.append(f"{edge[0]}--{edge[1]}")
        relational = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.relational.v1",
            config_hash=canonical_json_hash({"dim": "relational", "fields": ["relationships", "graph_edges"]}),
            present=bool(rel_tokens or rep.graph),
            fingerprint=canonical_json_hash({"relationships": rel_tokens, "graph": rep.graph}),
            tokens=sorted(set(rel_tokens)),
        )

        # 6. Context signature
        ctx_tokens = sorted(
            set(
                [f"domain:{ctx.domain}", f"modality:{ctx.modality.value}"]
                + [f"pre:{p}" for p in ctx.preconditions]
                + [f"app:{a}" for a in ctx.applicability_conditions]
                + [f"excl:{e}" for e in ctx.exclusions]
                + [f"env:{k}={v}" for k, v in ctx.environmental_conditions.items()]
            )
        )
        context = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.context.v1",
            config_hash=canonical_json_hash({"dim": "context", "fields": ["domain", "modality", "conditions"]}),
            present=True,
            fingerprint=canonical_json_hash(ctx.model_dump(mode="json")),
            tokens=ctx_tokens,
            metadata={"domain": ctx.domain, "modality": ctx.modality.value},
        )

        # 7. Outcome signature
        out_tokens = []
        if out.observed_outcome is not None:
            out_tokens.append(f"observed:{out.observed_outcome}")
        if out.expected_outcome is not None:
            out_tokens.append(f"expected:{out.expected_outcome}")
        out_tokens.extend(f"dist:{k}" for k in sorted(out.outcome_distribution.keys()))
        outcome = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.outcome.v1",
            config_hash=canonical_json_hash({"dim": "outcome", "fields": ["observed", "expected", "distribution"]}),
            present=bool(out_tokens or out.outcome_distribution),
            fingerprint=canonical_json_hash(out.model_dump(mode="json")),
            tokens=sorted(set(out_tokens)),
            numeric_vector=[float(out.outcome_distribution[k]) for k in sorted(out.outcome_distribution.keys())],
            metadata={"is_causal_claim": out.is_causal_claim},
        )

        # 8. Modality-specific signature
        mod_tokens = [f"modality:{ctx.modality.value}", f"family:{pattern.pattern_family.value}"]
        if rep.multimodal:
            mod_tokens.extend(f"mm:{k}" for k in sorted(rep.multimodal.keys()))
        modality = SignatureEntry(
            version="1.0.0",
            algorithm_id="veripattern.dna.modality.v1",
            config_hash=canonical_json_hash({"dim": "modality", "fields": ["modality", "family", "multimodal"]}),
            present=True,
            fingerprint=canonical_json_hash(
                {"modality": ctx.modality.value, "family": pattern.pattern_family.value, "mm": rep.multimodal}
            ),
            tokens=sorted(set(mod_tokens)),
        )

        return PatternDNA(
            pattern_id=pattern.pattern_id,
            pattern_version=pattern.version,
            structural=structural,
            semantic=semantic,
            temporal=temporal,
            statistical=statistical,
            relational=relational,
            context=context,
            outcome=outcome,
            modality=modality,
        )

    def compare(
        self,
        dna_a: PatternDNA,
        dna_b: PatternDNA,
        domain_weights: dict[str, float] | None = None,
        match_threshold: float = 0.6,
        min_coverage: float = 0.5,
        migration_adapters: dict[tuple[str, str], Any] | None = None,
    ) -> DNAComparisonResult:
        """Compare two PatternDNA instances across present dimensions with explicit coverage and uncertainty."""
        dim_scores: dict[str, float] = {}
        matching: list[str] = []
        mismatching: list[str] = []
        present_dims: list[str] = []
        missing_dims: list[str] = []
        compat_issues: list[str] = []
        limitations: list[str] = []
        aligned_overlap: float | None = None

        for dim in self.DIMENSIONS:
            sig_a: SignatureEntry = getattr(dna_a, dim)
            sig_b: SignatureEntry = getattr(dna_b, dim)
            if not (sig_a.present and sig_b.present):
                missing_dims.append(dim)
                limitations.append(f"Dimension '{dim}' missing in one or both patterns.")
                continue
            present_dims.append(dim)

            # Check algorithm_id, major schema version, AND config_hash compatibility before numerical comparison
            maj_a = sig_a.version.split(".")[0]
            maj_b = sig_b.version.split(".")[0]
            migrated_from: str | None = None
            cfg_mismatch = bool(sig_a.config_hash and sig_b.config_hash and sig_a.config_hash != sig_b.config_hash)
            if sig_a.algorithm_id != sig_b.algorithm_id or maj_a != maj_b or cfg_mismatch:
                adapter = (
                    migration_adapters.get((sig_a.config_hash, sig_b.config_hash))
                    if migration_adapters and cfg_mismatch
                    else None
                )
                if adapter is not None and sig_a.algorithm_id == sig_b.algorithm_id and maj_a == maj_b:
                    sig_a = adapter(sig_a)
                    migrated_from = f"{dim}:{sig_b.config_hash}"
                else:
                    reason = (
                        f"config_hash mismatch ({sig_a.config_hash[:10]} != {sig_b.config_hash[:10]})"
                        if cfg_mismatch
                        else f"encoder/version mismatch ({sig_a.algorithm_id}@{sig_a.version} vs {sig_b.algorithm_id}@{sig_b.version})"
                    )
                    compat_issues.append(f"INCOMPATIBLE_SIGNATURE: Dimension '{dim}' {reason}.")
                    dim_scores[dim] = 0.0
                    mismatching.append(dim)
                    continue
            if migrated_from:
                limitations.append(f"Applied explicit config migration adapter for {migrated_from}.")

            scores_parts: list[float] = []
            if sig_a.tokens or sig_b.tokens:
                scores_parts.append(_jaccard(sig_a.tokens, sig_b.tokens))

            if sig_a.named_features and sig_b.named_features:
                keys_a = set(sig_a.named_features.keys())
                keys_b = set(sig_b.named_features.keys())
                common = sorted(keys_a & keys_b)
                feat_jacc = len(common) / max(1, len(keys_a | keys_b))
                aligned_overlap = round(feat_jacc, 4)
                if common:
                    va = [sig_a.named_features[k] for k in common]
                    vb = [sig_b.named_features[k] for k in common]
                    cos = _cosine(va, vb) or 0.0
                    scores_parts.append(cos * feat_jacc)
                else:
                    limitations.append(
                        f"Dimension '{dim}' features {sorted(keys_a)} and {sorted(keys_b)} share 0 aligned feature names."
                    )
                    scores_parts.append(0.0)
            elif sig_a.numeric_vector and sig_b.numeric_vector:
                cos = _cosine(sig_a.numeric_vector, sig_b.numeric_vector)
                if cos is not None:
                    scores_parts.append(cos)
                else:
                    limitations.append(
                        f"Dimension '{dim}' numeric vectors have incompatible lengths "
                        f"({len(sig_a.numeric_vector)} vs {len(sig_b.numeric_vector)})."
                    )

            if not scores_parts:
                score = 1.0 if sig_a.fingerprint == sig_b.fingerprint else 0.0
            else:
                score = sum(scores_parts) / len(scores_parts)

            dim_scores[dim] = round(score, 4)
            if score >= match_threshold:
                matching.append(dim)
            else:
                mismatching.append(dim)

        context_diffs = self._context_differences(dna_a, dna_b)
        domain_match = dna_a.context.metadata.get("domain") == dna_b.context.metadata.get("domain")
        modality_match = dna_a.context.metadata.get("modality") == dna_b.context.metadata.get("modality")

        coverage = round(len(present_dims) / len(self.DIMENSIONS), 4)
        min_cov_met = coverage >= min_coverage

        raw_composite: float | None = None
        composite: float | None = None
        if dim_scores:
            weights = domain_weights or {}
            total_w = 0.0
            weighted_sum = 0.0
            for dim, sc in dim_scores.items():
                w = float(weights.get(dim, 1.0))
                weighted_sum += w * sc
                total_w += w
            if total_w > 0:
                raw_composite = round(weighted_sum / total_w, 4)
                # Penalize composite similarity when dimension coverage falls below min_coverage
                cov_factor = 1.0 if min_cov_met else (coverage / max(1e-6, min_coverage))
                composite = round(raw_composite * cov_factor, 4)

        if not min_cov_met:
            uncertainty = "high"
            limitations.append(
                f"Low DNA dimension coverage ({coverage:.2f} < {min_coverage:.2f}); similarity penalized and uncertain."
            )
        elif coverage >= 0.75 and domain_match and modality_match:
            uncertainty = "low"
        else:
            uncertainty = "medium"

        explanation_parts = [f"Coverage {len(present_dims)}/{len(self.DIMENSIONS)} dimensions ({coverage:.2f}, uncertainty={uncertainty})."]
        if matching:
            explanation_parts.append(f"Matched on {', '.join(matching)}.")
        if mismatching:
            explanation_parts.append(f"Diverged on {', '.join(mismatching)}.")
        if compat_issues:
            explanation_parts.append("Signature compatibility issues detected.")
        if context_diffs:
            explanation_parts.append(f"Context differences: {'; '.join(context_diffs)}.")

        claims = {
            "signature_status": "INCOMPATIBLE_SIGNATURE" if any("INCOMPATIBLE_SIGNATURE" in c for c in compat_issues) else "COMPATIBLE",
            "representation_similar": bool(composite is not None and composite >= match_threshold and min_cov_met and not compat_issues),
            "patterns_equivalent": bool(composite is not None and composite >= 0.90 and domain_match and modality_match and min_cov_met and not compat_issues),
            "context_applicable": "requires_PatternApplicabilityReport",
            "predictively_validated": "requires_TransferExperimentReport",
        }

        return DNAComparisonResult(
            source_pattern_id=dna_a.pattern_id,
            target_pattern_id=dna_b.pattern_id,
            dimension_scores=dim_scores,
            raw_composite_score=raw_composite,
            composite_score=composite,
            dimension_coverage=coverage,
            min_coverage_met=min_cov_met,
            uncertainty=uncertainty,
            present_dimensions=present_dims,
            missing_dimensions=missing_dims,
            domain_match=domain_match,
            modality_match=modality_match,
            matching_dimensions=matching,
            mismatching_dimensions=mismatching,
            signature_compatibility_issues=compat_issues,
            aligned_feature_overlap=aligned_overlap,
            claim_distinctions=claims,
            context_differences=context_diffs,
            confidence_limitations=limitations,
            explanation=" ".join(explanation_parts),
        )

    def benchmark_calibration(
        self,
        labelled_pairs: list[tuple[PatternDefinition, PatternDefinition, str]],
        *,
        candidate_thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8),
    ) -> dict[str, Any]:
        """Evaluate DNA discrimination on labelled pairs ('same', 'related', 'unrelated', 'conflicting', 'sparse')."""
        by_label: dict[str, list[float]] = {}
        eval_rows: list[tuple[str, float]] = []
        for pa, pb, label in labelled_pairs:
            res = self.compare(self.generate(pa), self.generate(pb))
            sc = float(res.composite_score or 0.0)
            by_label.setdefault(label, []).append(sc)
            eval_rows.append((label, sc))

        best_th = candidate_thresholds[0]
        best_acc = -1.0
        for th in candidate_thresholds:
            correct = sum(
                1
                for lbl, sc in eval_rows
                if ((lbl in ("same", "related") and sc >= th) or (lbl in ("unrelated", "conflicting", "sparse") and sc < th))
            )
            acc = correct / max(1, len(eval_rows))
            if acc > best_acc:
                best_acc = acc
                best_th = th

        mean_by_label = {k: round(sum(v) / max(1, len(v)), 4) for k, v in by_label.items()}
        return {
            "recommended_threshold": best_th,
            "calibration_accuracy": round(best_acc, 4),
            "mean_scores_by_label": mean_by_label,
            "pair_count": len(eval_rows),
        }

    @staticmethod
    def _context_differences(dna_a: PatternDNA, dna_b: PatternDNA) -> list[str]:
        diffs: list[str] = []
        dom_a = dna_a.context.metadata.get("domain")
        dom_b = dna_b.context.metadata.get("domain")
        if dom_a != dom_b:
            diffs.append(f"domain ({dom_a} vs {dom_b})")
        mod_a = dna_a.context.metadata.get("modality")
        mod_b = dna_b.context.metadata.get("modality")
        if mod_a != mod_b:
            diffs.append(f"modality ({mod_a} vs {mod_b})")
        only_a = set(dna_a.context.tokens) - set(dna_b.context.tokens)
        only_b = set(dna_b.context.tokens) - set(dna_a.context.tokens)
        if only_a or only_b:
            diffs.append(f"condition_tokens_delta={len(only_a) + len(only_b)}")
        return diffs
