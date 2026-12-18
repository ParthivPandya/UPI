"""PatternEngine: unified Python SDK orchestrating all UPI engines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from veripattern.composition.engine import CompositionResult, PatternCompositionEngine
from veripattern.contradiction.engine import ContradictionAnalysis, ContradictionEngine
from veripattern.core.migrations import migrate_envelope
from veripattern.core.models import (
    ApplicabilityProfile,
    DetectorCompatibilityReport,
    DetectorImplementation,
    EvaluationRecord,
    EvaluationRequest,
    EvidenceBundle,
    Modality,
    PatternApplicabilityReport,
    PatternDefinition,
    PatternExecutionContract,
    PatternOccurrence,
    PatternPack,
    PatternVersion,
    ReplicationEvidence,
)
from veripattern.core.serialization import to_json_ld, to_prov_o, to_rdf_turtle, to_shacl_turtle
from veripattern.detectors.base import UnsupportedDetectorError
from veripattern.detectors.registry import DetectorRegistry
from veripattern.discovery.base import DiscoveryCandidate
from veripattern.discovery.engine import PatternDiscoveryEngine
from veripattern.dna.engine import PatternDNAEngine
from veripattern.dna.models import DNAComparisonResult, PatternDNA
from veripattern.drift.monitor import DriftMonitor, DriftReport
from veripattern.evolution.engine import PatternEvolutionEngine
from veripattern.explanation.engine import PatternExplanation, PatternExplanationEngine
from veripattern.explanation.scorecard import PatternScorecard, build_scorecard
from veripattern.ingestion.engine import DatasetBundle, UniversalIngestionEngine
from veripattern.leakage import LeakageAuditor, LeakageAuditReport
from veripattern.matching.engine import HybridMatchingEngine, MatchResult
from veripattern.matching.scanner import OccurrenceScanner
from veripattern.packs.manager import PatternPackManager, TrustedKeyStore
from veripattern.storage.base import StorageBackend
from veripattern.storage.sqlite_backend import SQLiteStorageBackend
from veripattern.transfer.engine import (
    CompatibilityReport,
    TransferabilityEngine,
    TransferBatchReport,
    TransferExperimentReport,
)
from veripattern.validation.engine import ValidationEngine


class PatternEngine:
    """
    Primary Python SDK entry point for VeriPattern (formerly UPI).
    Works local-first with SQLite by default, no LLM/GPU/vector-DB required.
    """

    def __init__(self, storage: StorageBackend | str | Path = ":memory:") -> None:
        if isinstance(storage, StorageBackend):
            self.storage = storage
        else:
            self.storage = SQLiteStorageBackend(storage)

        self.dna_engine = PatternDNAEngine()
        self.detectors = DetectorRegistry()
        self.ingestion = UniversalIngestionEngine()
        self.discovery = PatternDiscoveryEngine(self.dna_engine)
        self.validation = ValidationEngine()
        self.matching = HybridMatchingEngine(self.dna_engine)
        self.scanner = OccurrenceScanner(self.detectors)
        self.contradiction = ContradictionEngine(self.dna_engine)
        self.composition = PatternCompositionEngine()
        self.transfer = TransferabilityEngine(self.detectors)
        self.evolution = PatternEvolutionEngine(self.storage)
        self.drift = DriftMonitor()
        self.explanation = PatternExplanationEngine()
        self.packs = PatternPackManager()

    # --- Engine 1: Ingestion ---
    def rotate_fingerprint_key(
        self,
        new_key: bytes | None = None,
        *,
        new_key_id: str | None = None,
        scope: str | None = None,
    ) -> str:
        """Rotate the active HMAC fingerprint key without producing false zero-overlap across keys."""
        return self.ingestion.rotate_fingerprint_key(new_key, new_key_id=new_key_id, scope=scope)

    def ingest(
        self,
        source: Any,
        *,
        modality: Modality | str = Modality.TABULAR,
        domain: str = "general",
        dataset_id: str | None = None,
        dataset_version: str = "1.0.0",
        source_id: str = "",
        missing_strategy: str | None = None,
        evaluation_mode: bool = False,
        timestamp_column: str | None = None,
        order_policy: str = "preserve",
        redact_pii: bool = False,
        target_column: str | None = None,
        exclude_columns: list[str] | None = None,
        forecast_horizon: int = 0,
        include_target_in_features: bool = False,
        fingerprint_key: bytes | None = None,
        fingerprint_key_id: str | None = None,
        fingerprint_key_scope: str | None = None,
        compute_fingerprints: bool = True,
    ) -> DatasetBundle:
        return self.ingestion.ingest(
            source,
            modality=modality,
            domain=domain,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            source_id=source_id,
            missing_strategy=missing_strategy,
            evaluation_mode=evaluation_mode,
            timestamp_column=timestamp_column,
            order_policy=order_policy,  # type: ignore[arg-type]
            redact_pii=redact_pii,
            target_column=target_column,
            exclude_columns=exclude_columns,
            forecast_horizon=forecast_horizon,
            include_target_in_features=include_target_in_features,
            fingerprint_key=fingerprint_key,
            fingerprint_key_id=fingerprint_key_id,
            fingerprint_key_scope=fingerprint_key_scope,
            compute_fingerprints=compute_fingerprints,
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
        request: EvaluationRequest | None = None,
        replication: ReplicationEvidence | None = None,
        is_independent_replication: bool | None = None,
        shared_sample_overlap_ratio: float | None = None,
        source_id: str = "",
        cohort_id: str = "",
        collection_period: str = "",
        independence_method: str = "none",
        independence_justification: str = "",
        group_column: str | None = None,
        correction_method: str = "benjamini_hochberg",
        hypothesis_count: int | None = None,
        family_p_values: list[float] | None = None,
        p_value_aggregation: str = "fisher",
        alpha: float = 0.05,
        seed: int = 42,
        n_bootstrap: int = 200,
        n_permutations: int = 200,
        trusted_keys: TrustedKeyStore | None = None,
        require_cryptographic_attestation: bool = False,
    ) -> EvaluationRecord:
        if request is not None:
            replication = replication or request.replication
            if is_independent_replication is None:
                is_independent_replication = request.is_independent_replication
            if shared_sample_overlap_ratio is None:
                shared_sample_overlap_ratio = request.shared_sample_overlap_ratio
            source_id = source_id or request.source_id
            cohort_id = cohort_id or request.cohort_id
            collection_period = collection_period or request.collection_period
            if independence_method == "none":
                independence_method = request.independence_method
            independence_justification = independence_justification or request.independence_justification
            group_column = group_column or request.group_column
            correction_method = request.correction_method
            hypothesis_count = hypothesis_count or request.hypothesis_count
            family_p_values = family_p_values or request.family_p_values
            p_value_aggregation = request.p_value_aggregation
            alpha = request.alpha
            seed = request.seed
            n_bootstrap = request.n_bootstrap
            n_permutations = request.n_permutations
            require_cryptographic_attestation = require_cryptographic_attestation or request.require_cryptographic_attestation

        pattern = candidate.pattern if isinstance(candidate, DiscoveryCandidate) else candidate
        evidences = self.storage.list_evidence(pattern.pattern_id)
        if isinstance(candidate, DiscoveryCandidate) and candidate.initial_evidence is not None:
            evidences = [candidate.initial_evidence] + evidences
        record = self.validation.evaluate(
            pattern,
            dataset=dataset,
            existing_evidence=evidences,
            replication=replication,
            is_independent_replication=is_independent_replication,
            shared_sample_overlap_ratio=shared_sample_overlap_ratio,
            source_id=source_id,
            cohort_id=cohort_id,
            collection_period=collection_period,
            independence_method=independence_method,
            independence_justification=independence_justification,
            group_column=group_column,
            correction_method=correction_method,
            hypothesis_count=hypothesis_count,
            family_p_values=family_p_values,
            p_value_aggregation=p_value_aggregation,
            alpha=alpha,
            seed=seed,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            trusted_keys=trusted_keys,
            require_cryptographic_attestation=require_cryptographic_attestation,
        )
        if dataset is not None and record.is_eligible:
            self._record_dataset_evidence_provenance(pattern, dataset)
        if self.storage.get_pattern(pattern.pattern_id) is not None:
            self.storage.add_evaluation(record)
            self.storage.save_pattern(pattern, operation="evaluate", rationale="Updated lifecycle after evaluation")
        return record

    @staticmethod
    def _record_dataset_evidence_provenance(pattern: PatternDefinition, dataset: DatasetBundle) -> None:
        pattern.evidence.dataset_refs = sorted(set(pattern.evidence.dataset_refs + [dataset.dataset_id]))
        if dataset.dataset_hash:
            pattern.evidence.dataset_hashes = sorted(
                set(pattern.evidence.dataset_hashes + [dataset.dataset_hash])
            )
        if dataset.source_id:
            pattern.evidence.source_ids = sorted(set(pattern.evidence.source_ids + [dataset.source_id]))
        if dataset.row_fingerprints:
            combined_fps = list(dict.fromkeys(pattern.evidence.row_fingerprints + dataset.row_fingerprints))
            pattern.evidence.row_fingerprints = combined_fps[:500]
            pattern.evidence.fingerprint_method = dataset.fingerprint_method
            pattern.evidence.fingerprint_key_id = dataset.fingerprint_key_id
            pattern.evidence.fingerprint_key_scope = dataset.fingerprint_key_scope
            pattern.evidence.fingerprint_coverage = round(
                max(pattern.evidence.fingerprint_coverage, dataset.fingerprint_coverage),
                4,
            )

    def evaluate_batch(
        self,
        candidates: list[DiscoveryCandidate | PatternDefinition],
        *,
        dataset: DatasetBundle | None = None,
        replication: ReplicationEvidence | None = None,
        is_independent_replication: bool | None = None,
        shared_sample_overlap_ratio: float | None = None,
        source_id: str = "",
        cohort_id: str = "",
        collection_period: str = "",
        independence_method: str = "none",
        independence_justification: str = "",
        group_column: str | None = None,
        correction_method: str = "benjamini_hochberg",
        p_value_aggregation: str = "fisher",
        alpha: float = 0.05,
        seed: int = 42,
        n_bootstrap: int = 200,
        n_permutations: int = 200,
    ) -> list[EvaluationRecord]:
        patterns = [c.pattern if isinstance(c, DiscoveryCandidate) else c for c in candidates]
        records = self.validation.evaluate_batch(
            patterns,
            dataset=dataset,
            replication=replication,
            is_independent_replication=is_independent_replication,
            shared_sample_overlap_ratio=shared_sample_overlap_ratio,
            source_id=source_id,
            cohort_id=cohort_id,
            collection_period=collection_period,
            independence_method=independence_method,
            independence_justification=independence_justification,
            group_column=group_column,
            correction_method=correction_method,
            p_value_aggregation=p_value_aggregation,
            alpha=alpha,
            seed=seed,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
        )
        for pat, rec in zip(patterns, records):
            if dataset is not None and rec.is_eligible:
                self._record_dataset_evidence_provenance(pat, dataset)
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
        viewer_tenant_id: str | None = None,
        top_k: int = 10,
        candidate_limit: int = 2000,
    ) -> list[MatchResult]:
        mod_str = modality.value if isinstance(modality, Modality) else modality
        if isinstance(input_data, str):
            by_id = self.storage.get_pattern(input_data)
            if by_id is not None and (
                viewer_tenant_id is None
                or by_id.visibility.value == "public"
                or by_id.tenant_id == viewer_tenant_id
            ):
                cands = self.storage.list_patterns(
                    domain=domain, modality=mod_str, viewer_tenant_id=viewer_tenant_id, limit=candidate_limit
                )
                return self.matching.search(by_id, cands, strategy=matching, top_k=top_k)
            if hasattr(self.storage, "search_patterns_ranked"):
                ranked = self.storage.search_patterns_ranked(
                    input_data, domain=domain, modality=mod_str, viewer_tenant_id=viewer_tenant_id, limit=top_k
                )
            else:
                pats = self.storage.list_patterns(
                    domain=domain, modality=mod_str, viewer_tenant_id=viewer_tenant_id, query=input_data, limit=top_k
                )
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
        all_patterns = self.storage.list_patterns(
            domain=domain, modality=mod_str, viewer_tenant_id=viewer_tenant_id, limit=candidate_limit
        )
        if isinstance(input_data, PatternDefinition):
            return self.matching.search(input_data, all_patterns, strategy=matching, top_k=top_k)
        if isinstance(input_data, dict):
            return self.matching.match_observation(input_data, all_patterns, domain=domain or "general")[:top_k]
        raise TypeError(f"Unsupported search input type: {type(input_data).__name__}")

    def check_detector_compatibility(
        self,
        pattern_id: str,
        *,
        target_dataset: DatasetBundle | None = None,
        target_modality: Modality | str | None = None,
        available_features: list[str] | None = None,
        target_schema: dict[str, Any] | None = None,
    ) -> DetectorCompatibilityReport:
        """Verify layered detector compatibility (modality, schema, units, sampling interval, version, applicability)."""
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")

        det_id = pat.representations.detector_id
        det_impl = self.storage.get_detector(det_id) if det_id else None
        req_mod = pat.context.modality
        tgt_mod = Modality(target_modality) if isinstance(target_modality, str) else target_modality
        if tgt_mod is None and target_dataset is not None:
            tgt_mod = target_dataset.modality

        schema: dict[str, Any] = dict(target_schema or {})
        if target_dataset is not None:
            schema.setdefault("modality", target_dataset.modality.value)
            schema.setdefault("domain", target_dataset.domain)
            schema.setdefault("sample_count", target_dataset.quality.sample_count)
            for k, v in (target_dataset.schema_info or {}).items():
                schema.setdefault(k, v)
        if tgt_mod is not None:
            schema["modality"] = tgt_mod.value
        if available_features is not None:
            schema["columns"] = list(available_features)

        missing_feats: list[str] = []
        cols = schema.get("columns") or schema.get("feature_columns")
        if isinstance(cols, list) and pat.structure.attributes:
            missing_feats = [f for f in pat.structure.attributes if f not in cols]

        reasons: list[str] = []
        warnings: list[str] = []
        if det_impl is None and pat.algorithm_id != "manual":
            warnings.append(f"DetectorImplementation '{det_id or pat.algorithm_id}' metadata not stored locally; resolving via DetectorRegistry.")

        try:
            det_plugin = self.detectors.resolve(pat)
            layer = det_plugin.check_compatibility(pat, schema)
            schema_issues = list(layer["issues"])
            compatible = bool(layer["compatible"])
            scanner_supported = True
            units_ok = bool(layer["units_compatible"])
            sampling_ok = bool(layer["sampling_compatible"])
            version_ok = bool(layer["version_compatible"])
            applicability_ok = bool(layer["applicability_compatible"])
            if compatible:
                reasons.append(
                    f"Detector '{det_plugin.detector_name}@{det_plugin.version}' passed layered schema/units/sampling/version checks."
                )
        except UnsupportedDetectorError as exc:
            schema_issues = [str(exc)]
            compatible = False
            scanner_supported = False
            units_ok = True
            sampling_ok = True
            version_ok = False
            applicability_ok = False

        return DetectorCompatibilityReport(
            pattern_id=pat.pattern_id,
            detector_id=det_id,
            algorithm_id=pat.algorithm_id,
            algorithm_version=pat.algorithm_version,
            required_modality=req_mod,
            target_modality=tgt_mod,
            compatible=compatible,
            executable_scanner_supported=scanner_supported,
            units_compatible=units_ok,
            sampling_compatible=sampling_ok,
            version_compatible=version_ok,
            applicability_compatible=applicability_ok,
            missing_features=missing_feats,
            schema_issues=schema_issues,
            reasons=reasons,
            warnings=warnings,
        )

    def check_applicability(
        self,
        pattern_id: str,
        *,
        domain: str | None = None,
        modality: Modality | str | None = None,
        features: list[str] | None = None,
        observation: dict[str, Any] | None = None,
        sample_count: int | None = None,
        target_dataset: DatasetBundle | None = None,
    ) -> PatternApplicabilityReport:
        """Compute explicit target-context applicability without conflating similarity with validity."""
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")

        prof = self.storage.get_applicability(pattern_id)
        tgt_domain = domain or (target_dataset.domain if target_dataset else pat.context.domain)
        tgt_mod_val = Modality(modality) if isinstance(modality, str) else (
            modality or (target_dataset.modality if target_dataset else pat.context.modality)
        )
        n_samples = sample_count if sample_count is not None else (
            target_dataset.quality.sample_count if target_dataset else None
        )

        valid_domains = (prof.valid_domains if prof and prof.valid_domains else [pat.context.domain])
        valid_mods = (prof.valid_modalities if prof and prof.valid_modalities else [pat.context.modality])
        req_feats = (prof.required_features if prof and prof.required_features else pat.structure.attributes)

        domain_match = tgt_domain in valid_domains
        modality_match = tgt_mod_val in valid_mods
        min_n = prof.min_sample_size if prof else 20
        sample_ok = n_samples is None or n_samples >= min_n

        avail_set: set[str] | None = None
        if features is not None:
            avail_set = set(features)
        elif observation is not None:
            avail_set = set(observation.keys())
        elif target_dataset is not None and hasattr(target_dataset.data, "columns"):
            avail_set = set(map(str, target_dataset.data.columns))

        missing_feats = [f for f in req_feats if avail_set is not None and f not in avail_set]
        out_of_bounds: dict[str, dict[str, float]] = {}
        if observation is not None and prof is not None:
            for feat, (lo, hi) in prof.numeric_bounds.items():
                if feat in observation and isinstance(observation[feat], (int, float)):
                    v = float(observation[feat])
                    if v < lo or v > hi:
                        out_of_bounds[feat] = {"value": v, "min": lo, "max": hi}

        exclusions = list(prof.exclusions if prof else pat.context.exclusions)
        warnings: list[str] = []
        if not domain_match:
            warnings.append(f"Target domain '{tgt_domain}' differs from validated domain(s) {valid_domains}; run cross-domain transfer evaluation.")
        if not modality_match:
            warnings.append(f"Target modality '{tgt_mod_val.value}' outside {[m.value for m in valid_mods]}.")
        if not sample_ok:
            warnings.append(f"Sample count {n_samples} < minimum required {min_n}.")
        if missing_feats:
            warnings.append(f"Missing required features: {', '.join(missing_feats)}.")
        if out_of_bounds:
            warnings.append(f"Numeric bounds violated for: {', '.join(out_of_bounds.keys())}.")

        checks = [
            domain_match,
            modality_match,
            sample_ok,
            len(missing_feats) == 0,
            len(out_of_bounds) == 0,
        ]
        coverage = round(sum(1 for c in checks if c) / len(checks), 4)
        applicable = modality_match and sample_ok and not missing_feats and not out_of_bounds and (domain_match or len(req_feats) == 0)
        if applicable and not domain_match:
            recommendation = "transfer_validation_required"
        elif applicable:
            recommendation = "applicable_validate_locally"
        else:
            recommendation = "not_applicable_or_missing_requirements"

        return PatternApplicabilityReport(
            pattern_id=pat.pattern_id,
            target_domain=tgt_domain,
            target_modality=tgt_mod_val.value,
            applicable=applicable,
            coverage_score=coverage,
            domain_match=domain_match,
            modality_match=modality_match,
            sample_size_sufficient=sample_ok,
            missing_features=missing_feats,
            out_of_bounds_features=out_of_bounds,
            exclusions_triggered=exclusions if not domain_match else [],
            warnings=warnings,
            recommendation=recommendation,
        )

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

    def audit_leakage(self, X: Any, y: Any | None = None, **kwargs: Any) -> LeakageAuditReport:
        """Run VeriPattern's 10-point leakage audit across tabular or time-series inputs."""
        return LeakageAuditor().audit(X, y, **kwargs)

    def evaluate_transfer(
        self,
        pattern_id: str,
        X_target: Any,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        cv_strategy: Literal[
            "auto", "stratified", "kfold", "group", "walk_forward", "purged_walk_forward", "sliding_walk_forward"
        ] = "auto",
        eval_metric: str = "auto",
        feature_indices: list[int] | None = None,
        groups: np.ndarray | None = None,
        timestamps: Any | None = None,
        max_train_size: int | None = None,
        require_timestamps: bool = False,
        group_timestamps: bool = True,
        detector: Any = None,
        target_schema: dict[str, Any] | None = None,
        pattern_feature_fn: Any = None,
        pattern_feature_transformer: Any = None,
        estimator: Any = None,
        estimator_factory: Any = None,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        alpha: float = 0.05,
        min_effect_margin: float | None = None,
        equivalence_margin: float | None = None,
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
            strict_task_type=strict_task_type,
            cv_strategy=cv_strategy,
            eval_metric=eval_metric,
            feature_indices=feature_indices,
            groups=groups,
            timestamps=timestamps,
            max_train_size=max_train_size,
            require_timestamps=require_timestamps,
            group_timestamps=group_timestamps,
            detector=detector,
            target_schema=target_schema,
            pattern_feature_fn=pattern_feature_fn,
            pattern_feature_transformer=pattern_feature_transformer,
            estimator=estimator,
            estimator_factory=estimator_factory,
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            alpha=alpha,
            min_effect_margin=min_effect_margin,
            equivalence_margin=equivalence_margin,
            seed=seed,
        )

    def evaluate_transfer_batch(
        self,
        pattern_ids: list[str],
        X_target: np.ndarray,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        strict_task_type: bool = False,
        cv_strategy: Literal[
            "auto", "stratified", "kfold", "group", "walk_forward", "purged_walk_forward"
        ] = "auto",
        eval_metric: str = "auto",
        correction_method: Literal["benjamini_hochberg", "bonferroni"] = "benjamini_hochberg",
        holdout_fraction: float = 0.0,
        target_schema: dict[str, Any] | None = None,
        estimator: Any = None,
        estimator_factory: Any = None,
        n_splits: int = 5,
        alpha: float = 0.05,
        min_effect_margin: float | None = None,
        seed: int = 42,
    ) -> TransferBatchReport:
        pats = []
        for pid in pattern_ids:
            pat = self.storage.get_pattern(pid)
            if not pat:
                raise KeyError(f"Pattern not found: {pid}")
            pats.append(pat)
        return self.transfer.evaluate_transfer_batch(
            pats,
            X_target,
            y_target,
            target_domain=target_domain,
            task_type=task_type,
            strict_task_type=strict_task_type,
            cv_strategy=cv_strategy,
            eval_metric=eval_metric,
            correction_method=correction_method,
            holdout_fraction=holdout_fraction,
            target_schema=target_schema,
            estimator=estimator,
            estimator_factory=estimator_factory,
            n_splits=n_splits,
            alpha=alpha,
            min_effect_margin=min_effect_margin,
            seed=seed,
        )

    def build_execution_contract(
        self, pattern_id: str, *, X_sample: Any | None = None
    ) -> PatternExecutionContract:
        """Assemble the 3-part Universal Pattern Execution Contract (Knowledge + Detector + Evaluations + Conformance)."""
        pat = self.storage.get_pattern(pattern_id)
        if not pat:
            raise KeyError(f"Pattern not found: {pattern_id}")
        det_impl = (
            self.storage.get_detector(pat.representations.detector_id)
            if pat.representations.detector_id
            else None
        )
        det_plugin = self.detectors.resolve(pat)
        if det_impl is None:
            det_impl = DetectorImplementation(
                detector_id=det_plugin.detector_name,
                algorithm_id=pat.algorithm_id,
                algorithm_version=det_plugin.version,
                supported_modalities=list(det_plugin.supported_modalities),
                input_requirements={
                    "attributes": list(pat.structure.attributes),
                    "operating_conditions": dict(pat.context.operating_conditions),
                },
            )
        evals = self.storage.list_evaluations(pattern_id)
        checks: dict[str, bool] = {}
        passed = False
        if X_sample is not None:
            checks = self.detectors.verify_conformance(det_plugin, pat, X_sample)
            passed = all(checks.values())
        return PatternExecutionContract(
            knowledge=pat,
            detector_spec=det_impl,
            evaluation_records=evals,
            conformance_checks=checks,
            conformance_passed=passed,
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
        pack_path: PatternPack | str | Path,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        trusted_keys: TrustedKeyStore | None = None,
        require_signature: bool = True,
        allow_unsigned_local: bool = False,
        allow_downgrade: bool = False,
        pinned_key_fingerprint: str | None = None,
        expected_publisher_id: str | None = None,
    ) -> int:
        pack = pack_path if isinstance(pack_path, PatternPack) else self.packs.load_pack(pack_path)
        return self.packs.install_pack(
            pack,
            self.storage,
            signing_secret=signing_secret,
            ed25519_public_pem=ed25519_public_pem,
            trusted_keys=trusted_keys,
            require_signature=require_signature,
            allow_unsigned_local=allow_unsigned_local,
            allow_downgrade=allow_downgrade,
            pinned_key_fingerprint=pinned_key_fingerprint,
            expected_publisher_id=expected_publisher_id,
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
