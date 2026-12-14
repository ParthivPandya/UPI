"""Orchestrator for pluggable Pattern Discovery Algorithms."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from veripattern.core.models import Modality
from veripattern.discovery.audio import AudioDiscoveryAlgorithm
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.discovery.multimodal import CrossModalAlignmentAlgorithm, MultimodalAndMediaDiscoveryAlgorithm
from veripattern.discovery.novelty import NoveltyDetector
from veripattern.discovery.semantic import SemanticDiscoveryAlgorithm
from veripattern.discovery.sequential import SequentialDiscoveryAlgorithm
from veripattern.discovery.software import SoftwareASTDiscoveryAlgorithm
from veripattern.discovery.statistical import StatisticalDiscoveryAlgorithm
from veripattern.discovery.structural import StructuralDiscoveryAlgorithm
from veripattern.discovery.temporal import TemporalDiscoveryAlgorithm
from veripattern.dna.engine import PatternDNAEngine
from veripattern.ingestion.engine import DatasetBundle
from veripattern.storage.base import StorageBackend


class PatternDiscoveryEngine:
    """Manages discovery algorithm plugins and executes modality-appropriate discovery."""

    def __init__(self, dna_engine: PatternDNAEngine | None = None) -> None:
        self._algorithms: dict[str, DiscoveryAlgorithm] = {}
        self.dna_engine = dna_engine or PatternDNAEngine()
        self.novelty_detector = NoveltyDetector(self.dna_engine)
        self._register_defaults()

    def _register_defaults(self) -> None:
        for algo in (
            StatisticalDiscoveryAlgorithm(),
            TemporalDiscoveryAlgorithm(),
            SequentialDiscoveryAlgorithm(),
            StructuralDiscoveryAlgorithm(),
            SemanticDiscoveryAlgorithm(),
            SoftwareASTDiscoveryAlgorithm(),
            MultimodalAndMediaDiscoveryAlgorithm(),
            CrossModalAlignmentAlgorithm(),
            AudioDiscoveryAlgorithm(),
        ):
            self.register_algorithm(algo)

    def register_algorithm(self, algorithm: DiscoveryAlgorithm) -> None:
        self._algorithms[algorithm.algorithm_id] = algorithm

    def list_algorithms(self) -> list[dict[str, Any]]:
        return [a.metadata().model_dump(mode="json") for a in self._algorithms.values()]

    def discover(
        self,
        dataset: DatasetBundle,
        *,
        algorithms: list[str] | None = None,
        storage: StorageBackend | None = None,
        detect_novelty: bool = True,
        parallel: bool = False,
        **kwargs: Any,
    ) -> list[DiscoveryCandidate]:
        # Multimodal datasets run cross-modal alignment + fan out to sub-datasets
        if dataset.modality == Modality.MULTIMODAL and isinstance(dataset.data, dict):
            all_cands: list[DiscoveryCandidate] = []
            xmodal_algo = self._algorithms.get("veripattern.cross_modal.v1")
            if xmodal_algo is not None:
                cands = xmodal_algo.discover(dataset, **kwargs)
                for c in cands:
                    c.pattern.evidence.dataset_refs = sorted(set(c.pattern.evidence.dataset_refs + [dataset.dataset_id]))
                    c.pattern.dna_snapshot = self.dna_engine.generate(c.pattern).model_dump(mode="json")
                all_cands.extend(cands)
            for sub_bundle in dataset.data.values():
                all_cands.extend(
                    self.discover(
                        sub_bundle,
                        algorithms=algorithms,
                        storage=storage,
                        detect_novelty=detect_novelty,
                        parallel=parallel,
                        **kwargs,
                    )
                )
            return all_cands

        selected: list[DiscoveryAlgorithm] = []
        for algo_id, algo in self._algorithms.items():
            if algorithms:
                if any(req in algo_id for req in algorithms):
                    selected.append(algo)
            elif dataset.modality in algo.supported_modalities:
                selected.append(algo)

        eligible_algos = [
            algo for algo in selected if dataset.modality in algo.supported_modalities or algorithms
        ]

        def _run_one(algo: DiscoveryAlgorithm) -> list[DiscoveryCandidate]:
            res = algo.discover(dataset, **kwargs)
            for c in res:
                c.pattern.evidence.dataset_refs = sorted(set(c.pattern.evidence.dataset_refs + [dataset.dataset_id]))
                if dataset.dataset_hash:
                    c.pattern.evidence.dataset_hashes = sorted(
                        set(c.pattern.evidence.dataset_hashes + [dataset.dataset_hash])
                    )
                if dataset.source_id:
                    c.pattern.evidence.source_ids = sorted(set(c.pattern.evidence.source_ids + [dataset.source_id]))
                if dataset.row_fingerprints and not c.pattern.evidence.row_fingerprints:
                    c.pattern.evidence.row_fingerprints = list(dataset.row_fingerprints[:500])
                    c.pattern.evidence.fingerprint_method = dataset.fingerprint_method
                    c.pattern.evidence.fingerprint_key_id = dataset.fingerprint_key_id
                    c.pattern.evidence.fingerprint_key_scope = dataset.fingerprint_key_scope
                    c.pattern.evidence.fingerprint_coverage = round(
                        min(1.0, len(c.pattern.evidence.row_fingerprints) / max(1, dataset.quality.sample_count)),
                        4,
                    )
                c.pattern.dna_snapshot = self.dna_engine.generate(c.pattern).model_dump(mode="json")
            return res

        candidates: list[DiscoveryCandidate] = []
        if parallel and len(eligible_algos) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(eligible_algos))) as pool:
                for batch in pool.map(_run_one, eligible_algos):
                    candidates.extend(batch)
        else:
            for algo in eligible_algos:
                candidates.extend(_run_one(algo))

        if detect_novelty and storage is not None and candidates:
            candidates = self.novelty_detector.classify(candidates, storage)

        return candidates

    def discover_stream(
        self,
        batches: Iterator[DatasetBundle],
        *,
        storage: StorageBackend | None = None,
        algorithms: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[list[DiscoveryCandidate]]:
        """Incremental streaming discovery across micro-batched DatasetBundles."""
        for batch in batches:
            yield self.discover(batch, algorithms=algorithms, storage=storage, detect_novelty=True, **kwargs)
