"""Structural / Graph motif discovery using NetworkX."""

from __future__ import annotations

from typing import Any

import networkx as nx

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


class StructuralDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers graph motifs (triangles, hub-stars, dense communities) in graph datasets."""

    algorithm_id = "veripattern.structural.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.GRAPH,)
    input_requirements = {"min_nodes": 3, "min_edges": 2}
    parameters = {"hub_degree_z": 1.5}
    complexity = "O(V + E)"
    license = "Apache-2.0"
    known_limitations = ["Subgraph isomorphism is bounded to triangles, stars, and cliques for tractability."]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        g = dataset.data
        if not isinstance(g, nx.Graph) or g.number_of_nodes() < 3:
            return []

        undirected = g.to_undirected() if g.is_directed() else g
        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []

        # 1. Triangle motif discovery
        tri_map = nx.triangles(undirected)
        total_triangles = sum(tri_map.values()) // 3
        if total_triangles >= 1:
            tri_nodes = [str(n) for n, c in tri_map.items() if c > 0][:15]
            pat_id = new_pattern_id("VP-GRF")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Triadic closure motif ({total_triangles} triangles)",
                description=f"Graph exhibits {total_triangles} triangle motifs with transitivity {nx.transitivity(undirected):.3f}.",
                pattern_family=PatternFamily.STRUCTURAL,
                pattern_type="triangle_motif",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure="A -- B -- C -- A",
                    entities=["A", "B", "C"],
                    relationships=[
                        {"source": "A", "target": "B", "relation": "connected"},
                        {"source": "B", "target": "C", "relation": "connected"},
                        {"source": "C", "target": "A", "relation": "connected"},
                    ],
                ),
                context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                representations=RepresentationBundle(
                    graph={"motif": "triangle", "edges": [["A", "B"], ["B", "C"], ["C", "A"]]},
                    numerical_features={
                        "triangle_count": float(total_triangles),
                        "transitivity": round(float(nx.transitivity(undirected)), 4),
                    },
                    detector_id=det.detector_id,
                ),
                tags=["graph", "triangle", "motif"],
            )
            occ = PatternOccurrence(
                pattern_id=pat_id,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                location={"sample_nodes": tri_nodes},
                match_score=1.0,
            )
            evi = EvidenceBundle(
                pattern_id=pat_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                split_name="discovery",
                sample_count=undirected.number_of_nodes(),
                positive_matches=len(tri_nodes),
                effect_size=round(float(nx.transitivity(undirected)), 4),
                methodology="nx_triangle_enumeration",
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[occ], initial_evidence=evi, detector=det))

        # 2. Hub-and-spoke star motif
        degrees = dict(undirected.degree())
        vals = list(degrees.values())
        if len(vals) >= 4:
            mean_d = sum(vals) / len(vals)
            var_d = sum((v - mean_d) ** 2 for v in vals) / len(vals)
            std_d = var_d ** 0.5
            hubs = [n for n, d in degrees.items() if std_d > 0 and (d - mean_d) / std_d >= 1.2]
            if hubs:
                pat_id = new_pattern_id("VP-HUB")
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Hub-and-spoke structural motif ({len(hubs)} hubs)",
                    description=f"High-degree hub nodes dominating local connectivity (mean degree={mean_d:.2f}).",
                    pattern_family=PatternFamily.STRUCTURAL,
                    pattern_type="hub_star_motif",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(
                        abstract_structure="HUB -> {SPOKE_1..SPOKE_k}",
                        entities=[str(h) for h in hubs[:10]],
                    ),
                    context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                    representations=RepresentationBundle(
                        graph={"motif": "star", "hub_count": len(hubs)},
                        numerical_features={"hub_count": float(len(hubs)), "max_degree": float(max(vals))},
                        detector_id=det.detector_id,
                    ),
                    tags=["graph", "hub", "star"],
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        return candidates
