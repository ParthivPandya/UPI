"""Async SDK wrapper (AsyncPatternEngine) for non-blocking asyncio applications."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from veripattern.core.models import EvaluationRecord, Modality, PatternDefinition
from veripattern.discovery.base import DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle
from veripattern.matching.engine import MatchResult
from veripattern.sdk.engine import PatternEngine
from veripattern.storage.base import StorageBackend


class AsyncPatternEngine:
    """Async/await interface over PatternEngine using thread-pool offloading."""

    def __init__(self, storage: StorageBackend | str | Path = ":memory:") -> None:
        self._sync = PatternEngine(storage=storage)

    async def ingest(
        self,
        source: Any,
        *,
        modality: Modality | str = Modality.TABULAR,
        domain: str = "general",
        dataset_id: str | None = None,
        redact_pii: bool = False,
    ) -> DatasetBundle:
        return await asyncio.to_thread(
            self._sync.ingest, source, modality=modality, domain=domain, dataset_id=dataset_id, redact_pii=redact_pii
        )

    async def discover(
        self, dataset: DatasetBundle, *, algorithms: list[str] | None = None, **kwargs: Any
    ) -> list[DiscoveryCandidate]:
        return await asyncio.to_thread(self._sync.discover, dataset, algorithms=algorithms, **kwargs)

    async def evaluate(
        self, candidate: DiscoveryCandidate | PatternDefinition, *, dataset: DatasetBundle | None = None, seed: int = 42
    ) -> EvaluationRecord:
        return await asyncio.to_thread(self._sync.evaluate, candidate, dataset=dataset, seed=seed)

    async def register(self, candidate: DiscoveryCandidate | PatternDefinition) -> PatternDefinition:
        return await asyncio.to_thread(self._sync.register, candidate)

    async def search(
        self, input_data: PatternDefinition | dict[str, Any] | str, *, matching: str = "hybrid", top_k: int = 10
    ) -> list[MatchResult]:
        return await asyncio.to_thread(self._sync.search, input_data, matching=matching, top_k=top_k)
