"""Semantic concept co-occurrence discovery over text and document datasets."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from veripattern.core.models import (
    ContextSpec,
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    RepresentationBundle,
    StructureSpec,
    new_pattern_id,
)
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "into", "their", "they", "will", "can",
        "about", "which", "when", "where", "then", "than", "also", "been", "being",
    }
)


def _tokenize(doc: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", doc.lower())
    return [t for t in tokens if t not in _STOPWORDS]


class SemanticDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers co-occurring semantic concept pairs using Pointwise Mutual Information (PMI)."""

    algorithm_id = "veripattern.semantic.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.TEXT, Modality.DOCUMENT)
    input_requirements = {"min_documents": 3}
    parameters = {"min_doc_freq": 2, "min_pmi": 0.5}
    complexity = "O(D * T^2)"
    license = "Apache-2.0"
    known_limitations = ["Lexical co-occurrence without external LLM; captures repeated concept structures."]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        docs: list[str] = dataset.data if isinstance(dataset.data, list) else []
        n_docs = len(docs)
        if n_docs < 3:
            return []

        min_df = int(kwargs.get("min_doc_freq", self.parameters["min_doc_freq"]))
        min_pmi = float(kwargs.get("min_pmi", self.parameters["min_pmi"]))
        doc_tokens = [set(_tokenize(d)) for d in docs]

        df: Counter[str] = Counter()
        pair_df: Counter[tuple[str, str]] = Counter()
        for toks in doc_tokens:
            for t in toks:
                df[t] += 1
            sorted_t = sorted(toks)
            for i in range(len(sorted_t)):
                for j in range(i + 1, len(sorted_t)):
                    pair_df[(sorted_t[i], sorted_t[j])] += 1

        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []
        scored: list[tuple[float, tuple[str, str], int]] = []

        for (a, b), cnt in pair_df.items():
            if cnt < min_df:
                continue
            p_ab = cnt / n_docs
            p_a = df[a] / n_docs
            p_b = df[b] / n_docs
            pmi = math.log2(p_ab / max(1e-12, p_a * p_b))
            if pmi >= min_pmi:
                scored.append((pmi, (a, b), cnt))

        scored.sort(reverse=True)
        for pmi, (a, b), cnt in scored[:8]:
            pat_id = new_pattern_id("VP-SEM")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Semantic concept pair: {a} <-> {b}",
                description=f"Concepts '{a}' and '{b}' co-occur in {cnt}/{n_docs} documents (PMI={pmi:.2f}).",
                pattern_family=PatternFamily.SEMANTIC,
                pattern_type="concept_cooccurrence",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure=f"concept_pair({a}, {b})",
                    entities=[a, b],
                    relationships=[{"source": a, "target": b, "relation": "co_occurs_with"}],
                ),
                context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                representations=RepresentationBundle(
                    semantic={"concepts": [a, b], "pmi": round(pmi, 4)},
                    numerical_features={"pmi": round(pmi, 4), "doc_freq": float(cnt)},
                    detector_id=det.detector_id,
                ),
                tags=["semantic", "cooccurrence", a, b],
            )
            evi = EvidenceBundle(
                pattern_id=pat_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                split_name="discovery",
                sample_count=n_docs,
                positive_matches=cnt,
                effect_size=round(pmi, 4),
                methodology="pmi_concept_cooccurrence",
            )
            occ = PatternOccurrence(
                pattern_id=pat_id,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                location={"terms": [a, b]},
                match_score=min(1.0, pmi / 4.0),
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[occ], initial_evidence=evi, detector=det))

        return candidates
