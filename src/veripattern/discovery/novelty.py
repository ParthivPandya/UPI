"""Novelty discovery: identifies patterns not matching existing registry entries."""

from __future__ import annotations

from veripattern.core.models import DiscoveryState, VerificationState, new_pattern_id
from veripattern.discovery.base import DiscoveryCandidate
from veripattern.dna.engine import PatternDNAEngine
from veripattern.storage.base import StorageBackend


class NoveltyDetector:
    """
    Compares newly discovered candidates against existing registry patterns.
    Assigns provisional UPI-NOVEL identifiers to unmatched patterns and NEVER auto-verifies them.
    """

    def __init__(self, dna_engine: PatternDNAEngine | None = None, novelty_threshold: float = 0.75) -> None:
        self.dna_engine = dna_engine or PatternDNAEngine()
        self.novelty_threshold = novelty_threshold

    def classify(
        self, candidates: list[DiscoveryCandidate], storage: StorageBackend
    ) -> list[DiscoveryCandidate]:
        existing = storage.list_patterns(limit=500)
        existing_dnas = [self.dna_engine.generate(p) for p in existing]

        for cand in candidates:
            cand_dna = self.dna_engine.generate(cand.pattern)
            max_sim = 0.0
            closest_id: str | None = None
            for ex, ex_dna in zip(existing, existing_dnas):
                comp = self.dna_engine.compare(cand_dna, ex_dna)
                if comp.composite_score is not None and comp.composite_score > max_sim:
                    max_sim = comp.composite_score
                    closest_id = ex.pattern_id

            if max_sim < self.novelty_threshold:
                cand.is_novel = True
                old_id = cand.pattern.pattern_id
                novel_id = new_pattern_id("VP-NOVEL")
                cand.pattern.pattern_id = novel_id
                cand.pattern.lifecycle.discovery_state = DiscoveryState.PROVISIONAL
                cand.pattern.lifecycle.verification_state = VerificationState.UNVERIFIED
                cand.pattern.metadata["novelty_max_similarity"] = round(max_sim, 4)
                cand.pattern.metadata["previous_candidate_id"] = old_id
                for occ in cand.occurrences:
                    occ.pattern_id = novel_id
                if cand.initial_evidence is not None:
                    cand.initial_evidence.pattern_id = novel_id
            else:
                cand.is_novel = False
                if closest_id:
                    cand.pattern.metadata["closest_existing_pattern_id"] = closest_id
                    cand.pattern.metadata["closest_existing_similarity"] = round(max_sim, 4)
        return candidates
