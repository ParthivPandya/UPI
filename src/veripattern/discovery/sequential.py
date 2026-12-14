"""Sequential & event-stream pattern discovery (frequent subsequences and state transitions)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from veripattern.core.models import (
    ContextSpec,
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    RepresentationBundle,
    StructureSpec,
    new_pattern_id,
)
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle


class SequentialDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers frequent ordered subsequences and Markov state transitions."""

    algorithm_id = "veripattern.sequential.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS)
    input_requirements = {"min_sequences": 3}
    parameters = {"min_support": 0.25, "min_confidence": 0.5, "max_ngram": 3}
    complexity = "O(N * L)"
    license = "Apache-2.0"
    known_limitations = [
        "Discovers contiguous n-grams and 1-step transitions; long-range gapped motifs require specialized miners.",
    ]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        seqs: list[list[str]] = dataset.data if isinstance(dataset.data, list) else []
        if len(seqs) < 2:
            return []

        min_support = float(kwargs.get("min_support", self.parameters["min_support"]))
        min_conf = float(kwargs.get("min_confidence", self.parameters["min_confidence"]))
        max_n = int(kwargs.get("max_ngram", self.parameters["max_ngram"]))
        n_seqs = len(seqs)
        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []

        # 1. Frequent ordered n-gram subsequences (document-level support across sequences)
        for k in range(2, max_n + 1):
            seq_support: Counter[tuple[str, ...]] = Counter()
            seq_locations: dict[tuple[str, ...], list[int]] = {}
            for s_idx, seq in enumerate(seqs):
                seen_in_seq: set[tuple[str, ...]] = set()
                for i in range(len(seq) - k + 1):
                    gram = tuple(seq[i : i + k])
                    if gram not in seen_in_seq:
                        seen_in_seq.add(gram)
                        seq_support[gram] += 1
                        seq_locations.setdefault(gram, []).append(s_idx)

            for gram, cnt in seq_support.most_common(10):
                support = cnt / n_seqs
                if support < min_support:
                    continue
                pat_id = new_pattern_id("VP-SEQ")
                gram_str = " -> ".join(gram)
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Frequent sequence: {gram_str}",
                    description=f"Ordered sequence '{gram_str}' observed in {cnt}/{n_seqs} sequences (support={support:.2f}).",
                    pattern_family=PatternFamily.SEQUENTIAL,
                    pattern_type="frequent_subsequence",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(
                        abstract_structure=gram_str,
                        events=list(gram),
                        sequences=[list(gram)],
                    ),
                    context=ContextSpec(
                        domain=dataset.domain,
                        modality=dataset.modality,
                        applicability_conditions=[f"min_sequence_length:{k}"],
                    ),
                    representations=RepresentationBundle(
                        symbolic={"sequence": list(gram), "length": k},
                        numerical_features={"support": round(support, 4), "count": float(cnt)},
                        detector_id=det.detector_id,
                    ),
                    outcomes=OutcomeSpec(
                        observed_outcome=gram[-1],
                        confidence=round(support, 4),
                        is_causal_claim=False,
                    ),
                    tags=["sequential", "subsequence"],
                )
                occs = [
                    PatternOccurrence(
                        pattern_id=pat_id,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"sequence_index": idx},
                        match_score=1.0,
                    )
                    for idx in seq_locations[gram][:25]
                ]
                evi = EvidenceBundle(
                    pattern_id=pat_id,
                    polarity=EvidencePolarity.POSITIVE,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    split_name="discovery",
                    sample_count=n_seqs,
                    positive_matches=cnt,
                    effect_size=round(support, 4),
                    methodology="frequent_subsequence_support",
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, initial_evidence=evi, detector=det))

        # 2. High-confidence state transitions (A -> B with lift > 1.1)
        unigram_counts: Counter[str] = Counter()
        bigram_counts: Counter[tuple[str, str]] = Counter()
        total_transitions = 0
        for seq in seqs:
            for tok in seq:
                unigram_counts[tok] += 1
            for i in range(len(seq) - 1):
                bigram_counts[(seq[i], seq[i + 1])] += 1
                total_transitions += 1

        total_tokens = max(1, sum(unigram_counts.values()))
        for (a, b), cnt in bigram_counts.most_common(10):
            conf = cnt / max(1, unigram_counts[a])
            p_b = unigram_counts[b] / total_tokens
            lift = conf / max(1e-9, p_b)
            if conf >= min_conf and lift > 1.1 and cnt >= 2:
                pat_id = new_pattern_id("VP-TRN")
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"State transition: {a} -> {b}",
                    description=f"Transition '{a}' -> '{b}' (confidence={conf:.2f}, lift={lift:.2f}).",
                    pattern_family=PatternFamily.SEQUENTIAL,
                    pattern_type="state_transition",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(
                        abstract_structure=f"{a} -> {b}",
                        events=[a, b],
                        sequences=[[a, b]],
                        relationships=[{"source": a, "target": b, "relation": "transitions_to"}],
                    ),
                    context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                    representations=RepresentationBundle(
                        symbolic={"from": a, "to": b},
                        numerical_features={"confidence": round(conf, 4), "lift": round(lift, 4), "count": float(cnt)},
                        detector_id=det.detector_id,
                    ),
                    outcomes=OutcomeSpec(observed_outcome=b, confidence=round(conf, 4), is_causal_claim=False),
                    tags=["sequential", "transition"],
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        return candidates
