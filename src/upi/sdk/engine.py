"""PatternEngine: unified Python SDK orchestrating all UPI engines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from upi.composition.engine import CompositionResult, PatternCompositionEngine
from upi.contradiction.engine import ContradictionAnalysis, ContradictionEngine
from upi.core.migrations import migrate_envelope
from upi.core.models import (
    ApplicabilityProfile,
    EvaluationRecord,
    EvidenceBundle,
    Modality,
    PatternDefinition,
    PatternOccurrence,
    PatternPack,
    PatternVersion,
)
from upi.core.serialization import to_json_ld, to_prov_o, to_rdf_turtle, to_shacl_turtle
from upi.discovery.base import DiscoveryCandidate
from upi.discovery.engine import PatternDiscoveryEngine
from upi.dna.engine import PatternDNAEngine
from upi.dna.models import DNAComparisonResult, PatternDNA
from upi.drift.monitor import DriftMonitor, DriftReport
from upi.evolution.engine import PatternEvolutionEngine
from upi.explanation.engine import PatternExplanation, PatternExplanationEngine
from upi.explanation.scorecard import PatternScorecard, build_scorecard
from upi.ingestion.engine import DatasetBundle, UniversalIngestionEngine
from upi.matching.engine import HybridMatchingEngine, MatchResult
from upi.matching.scanner import OccurrenceScanner
from upi.packs.manager import PatternPackManager
from upi.storage.base import StorageBackend
from upi.storage.sqlite_backend import SQLiteStorageBackend
from upi.transfer.engine import CompatibilityReport, TransferabilityEngine, TransferExperimentReport
from upi.validation.engine import ValidationEngine


class PatternEngine:
    """
    Primary Python SDK entry point for Universal Pattern Intelligence (UPI).
    Works local-first with SQLite by default, no LLM/GPU/vector-DB required.
    """

    def __init__(self, storage: StorageBackend | str | Path = ":memory:") -> None:
        if isinstance(storage, StorageBackend):
            self.storage = storage
        else:
            self.storage = SQLiteStorageBackend(storage)

        self.dna_engine = PatternDNAEngine()
        self.ingestion = UniversalIngestionEngine()
        self.discovery = PatternDiscoveryEngine(self.dna_engine)
        self.validation = ValidationEngine()
        self.matching = HybridMatchingEngine(self.dna_engine)
        self.scanner = OccurrenceScanner()
        self.contradiction = ContradictionEngine(self.dna_engine)
        self.composition = PatternCompositionEngine()
        self.transfer = TransferabilityEngine()
        self.evolution = PatternEvolutionEngine(self.storage)
        self.drift = DriftMonitor()
        self.explanation = PatternExplanationEngine()
        self.packs = PatternPackManager()

    # --- Engine 1: Ingestion ---
    def ingest(
        self,
        source: Any,
        *,
        modality: Modality | str = Modality.TABULAR,
        domain: str = "general",
        dataset_id: str | None = None,
        redact_pii: bool = False,
        target_column: str | None = None,
    ) -> DatasetBundle:
        return self.ingestion.ingest(
            source,
            modality=modality,
            domain=domain,
            dataset_id=dataset_id,
            redact_pii=redact_pii,
            target_column=target_column,
        )

    # --- Engine 2: Discovery ---
    def discover(
        self,
        dataset: DatasetBundle,
        *,
        algorithms: list[str] | None = None,
        detect_novelty: bool = True,
        parallel: bool = False,
        **kwargs: Any,
    ) -> list[DiscoveryCandidate]:
        return self.discovery.discover(
            dataset,
            algorithms=algorithms,
            storage=self.storage,
            detect_novelty=detect_novelty,
            parallel=parallel,
            **kwargs,
        )

    def find_occurrences(
        self, pattern_id: str, dataset: DatasetBundle, *, persist: bool = True
    ) -> list[PatternOccurrence]:
        """Scan an unseen DatasetBundle for occurrences of a registered pattern."""
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        occs = self.scanner.find_occurrences(pat, dataset)
        if persist and occs:
            self.storage.add_occurrences(occs)
        return occs

    # --- Engine 3 & 4: DNA & Validation ---
    def generate_dna(self, pattern: PatternDefinition) -> PatternDNA:
        return self.dna_engine.generate(pattern)

    def compare_dna(self, pat_a: PatternDefinition, pat_b: PatternDefinition) -> DNAComparisonResult:
        return self.dna_engine.compare(self.generate_dna(pat_a), self.generate_dna(pat_b))

    def evaluate(
        self,
        candidate: DiscoveryCandidate | PatternDefinition,
        *,
        dataset: DatasetBundle | None = None,
        is_independent_replication: bool | None = None,
        shared_sample_overlap_ratio: float = 0.0,
        cohort_id: str = "",
        group_column: str | None = None,
        correction_method: str = "benjamini_hochberg",
        hypothesis_count: int | None = None,
        seed: int = 42,
    ) -> EvaluationRecord:
        pattern = candidate.pattern if isinstance(candidate, DiscoveryCandidate) else candidate
        evidences = self.storage.list_evidence(pattern.pattern_id)
        if isinstance(candidate, DiscoveryCandidate) and candidate.initial_evidence is not None:
            evidences = [candidate.initial_evidence] + evidences
        record = self.validation.evaluate(
            pattern,
            dataset=dataset,
            existing_evidence=evidences,
            is_independent_replication=is_independent_replication,
            shared_sample_overlap_ratio=shared_sample_overlap_ratio,
            cohort_id=cohort_id,
            group_column=group_column,
            correction_method=correction_method,
            hypothesis_count=hypothesis_count,
            seed=seed,
        )
        if dataset is not None and record.is_eligible:
            pattern.evidence.dataset_refs = sorted(set(pattern.evidence.dataset_refs + [dataset.dataset_id]))
            if dataset.dataset_hash:
                pattern.evidence.dataset_hashes = sorted(
                    set(pattern.evidence.dataset_hashes + [dataset.dataset_hash])
                )
        if self.storage.get_pattern(pattern.pattern_id) is not None:
            self.storage.add_evaluation(record)
            self.storage.save_pattern(pattern, operation="evaluate", rationale="Updated lifecycle after evaluation")
        return record

    def evaluate_batch(
        self,
        candidates: list[DiscoveryCandidate | PatternDefinition],
        *,
        dataset: DatasetBundle | None = None,
        correction_method: str = "benjamini_hochberg",
        alpha: float = 0.05,
        seed: int = 42,
    ) -> list[EvaluationRecord]:
        patterns = [c.pattern if isinstance(c, DiscoveryCandidate) else c for c in candidates]
        records = self.validation.evaluate_batch(
            patterns, dataset=dataset, correction_method=correction_method, alpha=alpha, seed=seed
        )
        for pat, rec in zip(patterns, records):
            if self.storage.get_pattern(pat.pattern_id) is not None:
                self.storage.add_evaluation(rec)
                self.storage.save_pattern(pat, operation="evaluate", rationale="Batch FDR evaluation")
        return records

    # --- Engine 5: Registry ---
    def register(
        self,
        candidate: DiscoveryCandidate | PatternDefinition,
        *,
        evidence: EvaluationRecord | EvidenceBundle | None = None,
    ) -> PatternDefinition:
        if isinstance(candidate, DiscoveryCandidate):
            pattern = candidate.pattern
            self.storage.save_detector(candidate.detector)
            if pattern.dna_snapshot is None:
                pattern.dna_snapshot = self.generate_dna(pattern).model_dump(mode="json")
            self.storage.save_pattern(pattern, operation="create", rationale="Registered discovered candidate")
            if candidate.occurrences:
                self.storage.add_occurrences(candidate.occurrences)
            if candidate.initial_evidence is not None:
                self.storage.add_evidence(candidate.initial_evidence)
        else:
            pattern = candidate
            if pattern.dna_snapshot is None:
                pattern.dna_snapshot = self.generate_dna(pattern).model_dump(mode="json")
            self.storage.save_pattern(pattern, operation="create", rationale="Registered pattern")

        if isinstance(evidence, EvaluationRecord):
            self.storage.add_evaluation(evidence)
        elif isinstance(evidence, EvidenceBundle):
            self.storage.add_evidence(evidence)

        self.storage.append_audit_log("sdk", "register_pattern", pattern.pattern_id, {"domain": pattern.context.domain})
        return pattern

    def add_evidence(self, evidence: EvidenceBundle) -> None:
        self.storage.add_evidence(evidence)

    def add_occurrences(self, occurrences: list[PatternOccurrence]) -> int:
        return self.storage.add_occurrences(occurrences)

    def get_pattern(self, pattern_id: str) -> PatternDefinition | None:
        return self.storage.get_pattern(pattern_id)

    def list_patterns(self, **filters: Any) -> list[PatternDefinition]:
        return self.storage.list_patterns(**filters)

    def list_versions(self, pattern_id: str) -> list[PatternVersion]:
        return self.storage.list_versions(pattern_id)

    # --- Engine 6: Hybrid Matching & Applicability ---
    def search(
        self,
        input_data: PatternDefinition | dict[str, Any] | str,
        *,
        matching: str = "hybrid",
        domain: str | None = None,
        modality: Modality | str | None = None,
        top_k: int = 10,
        candidate_limit: int = 2000,
    ) -> list[MatchResult]:
        mod_str = modality.value if isinstance(modality, Modality) else modality
        if isinstance(input_data, str):
            by_id = self.storage.get_pattern(input_data)
            if by_id is not None:
                cands = self.storage.list_patterns(domain=domain, modality=mod_str, limit=candidate_limit)
                return self.matching.search(by_id, cands, strategy=matching, top_k=top_k)
            if hasattr(self.storage, "search_patterns_ranked"):
                ranked = self.storage.search_patterns_ranked(input_data, domain=domain, modality=mod_str, limit=top_k)
            else:
                pats = self.storage.list_patterns(domain=domain, modality=mod_str, query=input_data, limit=top_k)
                ranked = [(p, 0.5) for p in pats]
            return [
                MatchResult(
                    pattern=p,
                    strategy="lexical_ranked",
                    score=sc,
                    classification="similar",
                    applicable=False,
                    reasons=[f"Matched lexical query '{input_data}' (relevance={sc:.4f})."],
                )
                for p, sc in ranked
            ]
        all_patterns = self.storage.list_patterns(domain=domain, modality=mod_str, limit=candidate_limit)
        if isinstance(input_data, PatternDefinition):
            return self.matching.search(input_data, all_patterns, strategy=matching, top_k=top_k)
        if isinstance(input_data, dict):
            return self.matching.match_observation(input_data, all_patterns, domain=domain or "general")[:top_k]
        raise TypeError(f"Unsupported search input type: {type(input_data).__name__}")

    def evaluate_applicability(
        self,
        matches: list[MatchResult],
        *,
        observation: dict[str, Any] | None = None,
        domain: str | None = None,
        modality: Modality | str | None = None,
        sample_count: int | None = None,
    ) -> list[MatchResult]:
        """Enforce stored ApplicabilityProfiles (domain, modality, required features, numeric bounds, exclusions)."""
        mod_val = Modality(modality) if isinstance(modality, str) else modality
        for m in matches:
            prof: ApplicabilityProfile | None = self.storage.get_applicability(m.pattern.pattern_id)
            if prof is None:
                continue
            if domain and prof.valid_domains and domain not in prof.valid_domains:
                m.applicable = False
                m.warnings.append(f"Domain '{domain}' outside valid_domains {prof.valid_domains}.")
            if mod_val and prof.valid_modalities and mod_val not in prof.valid_modalities:
                m.applicable = False
                m.warnings.append(f"Modality '{mod_val.value}' outside valid_modalities.")
            if sample_count is not None and sample_count < prof.min_sample_size:
                m.applicable = False
                m.warnings.append(f"Sample size {sample_count} < min_sample_size {prof.min_sample_size}.")
            if observation is not None:
                missing = [f for f in prof.required_features if f not in observation]
                if missing:
                    m.applicable = False
                    m.warnings.append(f"Missing required features: {', '.join(missing)}.")
                for feat, (lo, hi) in prof.numeric_bounds.items():
                    if feat in observation and isinstance(observation[feat], (int, float)):
                        val = float(observation[feat])
                        if val < lo or val > hi:
                            m.applicable = False
                            m.warnings.append(f"Feature '{feat}'={val} outside bounds [{lo}, {hi}].")
            if prof.exclusions:
                m.warnings.append(f"Exclusions apply: {', '.join(prof.exclusions)}")
        return matches

    # --- Engine 7: Contradiction, Composition, Transferability, Evolution, Drift ---
    def analyze_contradiction(self, pattern_a_id: str, pattern_b_id: str, *, persist: bool = True) -> ContradictionAnalysis:
        pa = self.storage.get_pattern(pattern_a_id)
        pb = self.storage.get_pattern(pattern_b_id)
        if not pa or not pb:
            raise KeyError("Both pattern IDs must exist in the registry.")
        analysis = self.contradiction.analyze(pa, pb)
        if persist and analysis.is_contradiction:
            rel = self.contradiction.to_relationship(analysis)
            self.storage.add_relationship(rel)
        return analysis

    def compose(
        self,
        pattern_ids: list[str],
        *,
        grammar: str | None = None,
        name: str | None = None,
        order_support_ratio: float | None = None,
        persist: bool = True,
    ) -> CompositionResult:
        pats = [self.storage.get_pattern(pid) for pid in pattern_ids]
        if any(p is None for p in pats):
            raise KeyError("All pattern_ids must exist in registry.")
        res = self.composition.compose(
            [p for p in pats if p is not None],
            grammar=grammar,
            name=name,
            order_support_ratio=order_support_ratio,
        )
        if persist:
            self.register(res.composed_pattern)
        return res

    def assess_transfer_compatibility(self, pattern_id: str, target_dataset: DatasetBundle) -> CompatibilityReport:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return self.transfer.assess_compatibility(pat, target_dataset)

    def evaluate_transfer(
        self,
        pattern_id: str,
        X_target: np.ndarray,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        feature_indices: list[int] | None = None,
        groups: np.ndarray | None = None,
        pattern_feature_fn: Any = None,
        n_splits: int = 5,
        seed: int = 42,
    ) -> TransferExperimentReport:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return self.transfer.evaluate_transfer(
            pat,
            X_target,
            y_target,
            target_domain=target_domain,
            task_type=task_type,
            feature_indices=feature_indices,
            groups=groups,
            pattern_feature_fn=pattern_feature_fn,
            n_splits=n_splits,
            seed=seed,
        )

    def explain(self, pattern_id: str) -> PatternExplanation:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        evs = self.storage.list_evidence(pattern_id)
        evals = self.storage.list_evaluations(pattern_id)
        return self.explanation.explain_pattern(pat, evidences=evs, latest_eval=evals[-1] if evals else None)

    def scorecard(self, pattern_id: str) -> PatternScorecard:
        """Build a transparent quality, replication, and negative-evidence scorecard for a pattern."""
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return build_scorecard(
            pat,
            self.storage.list_evidence(pattern_id),
            self.storage.list_evaluations(pattern_id),
        )

    def check_input_drift(self, reference: np.ndarray, current: np.ndarray) -> DriftReport:
        return self.drift.detect_input_drift(reference, current)

    # --- Packs & Interop ---
    def export_pack(
        self,
        pack_id: str,
        name: str,
        output_path: str | Path,
        *,
        pattern_ids: list[str] | None = None,
        signing_secret: str | None = None,
        ed25519_private_pem: bytes | None = None,
    ) -> PatternPack:
        pats = (
            [self.storage.get_pattern(pid) for pid in pattern_ids]
            if pattern_ids
            else self.storage.list_patterns(limit=500)
        )
        valid_pats = [p for p in pats if p is not None]
        pack = self.packs.create_pack(
            pack_id,
            name,
            valid_pats,
            signing_secret=signing_secret,
            ed25519_private_pem=ed25519_private_pem,
        )
        self.packs.export_pack(pack, output_path)
        return pack

    def install_pack(
        self,
        pack_path: str | Path,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        require_signature: bool = True,
        allow_unsigned_local: bool = False,
    ) -> int:
        pack = self.packs.load_pack(pack_path)
        return self.packs.install_pack(
            pack,
            self.storage,
            signing_secret=signing_secret,
            ed25519_public_pem=ed25519_public_pem,
            require_signature=require_signature,
            allow_unsigned_local=allow_unsigned_local,
        )

    def export_json_ld(self, pattern_id: str) -> dict[str, Any]:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return to_json_ld(pat)

    def export_prov_o(self, pattern_id: str) -> dict[str, Any]:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return to_prov_o(pat)

    def export_rdf_turtle(self, pattern_id: str) -> str:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return to_rdf_turtle(pat)

    def export_shacl_turtle(self, pattern_id: str) -> str:
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        return to_shacl_turtle(pat)

    @staticmethod
    def migrate_envelope(payload: dict[str, Any], target_version: str = "1.1.0") -> dict[str, Any]:
        return migrate_envelope(payload, target_version=target_version)
