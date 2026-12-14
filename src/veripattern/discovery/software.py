"""Software AST structural and anti-pattern discovery."""

from __future__ import annotations

import ast
from collections import Counter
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


class SoftwareASTDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers AST patterns, nested-loop complexity, broad-excepts, import dependency cycles, and optional tree-sitter structures."""

    algorithm_id = "veripattern.software_ast.v1"
    algorithm_version = "1.1.0"
    supported_modalities = (Modality.CODE,)
    input_requirements = {"language": "python (plus optional tree-sitter languages)"}
    parameters = {"min_occurrences": 1}
    complexity = "O(AST nodes)"
    license = "Apache-2.0"
    known_limitations = ["Dependency-cycle detection checks intra-bundle imports by module stem."]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        payload = dataset.data
        if not isinstance(payload, dict) or "asts" not in payload:
            return []
        asts: dict[str, ast.AST] = payload["asts"]
        sources: dict[str, str] = payload.get("sources", {})
        det = self.metadata()
        broad_except_locs: list[dict[str, Any]] = []
        nested_loop_locs: list[dict[str, Any]] = []
        call_counts: Counter[str] = Counter()
        dep_graph = nx.DiGraph()

        for fname, tree in asts.items():
            mod_name = fname.rsplit(".", 1)[0].replace("/", ".").replace("\\", ".")
            dep_graph.add_node(mod_name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        dep_graph.add_edge(mod_name, alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    dep_graph.add_edge(mod_name, node.module)
                if isinstance(node, ast.ExceptHandler) and (
                    node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
                ):
                    broad_except_locs.append({"file": fname, "line": getattr(node, "lineno", 0)})
                if isinstance(node, (ast.For, ast.While)):
                    for child in ast.iter_child_nodes(node):
                        if any(isinstance(sub, (ast.For, ast.While)) for sub in ast.walk(child)):
                            nested_loop_locs.append({"file": fname, "line": getattr(node, "lineno", 0)})
                            break
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        call_counts[node.func.id] += 1
                    elif isinstance(node.func, ast.Attribute):
                        call_counts[node.func.attr] += 1

        candidates: list[DiscoveryCandidate] = []
        if broad_except_locs:
            pat_id = new_pattern_id("VP-AST")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name="Broad exception handler AST pattern",
                description=f"Detected {len(broad_except_locs)} bare or broad 'except Exception' handlers.",
                pattern_family=PatternFamily.SOFTWARE,
                pattern_type="ast_broad_except",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure="Try -> ExceptHandler(type=None|Exception)",
                    entities=["Try", "ExceptHandler"],
                ),
                context=ContextSpec(domain=dataset.domain, modality=Modality.CODE),
                representations=RepresentationBundle(
                    symbolic={"ast_node": "ExceptHandler", "broad": True},
                    numerical_features={"count": float(len(broad_except_locs))},
                    detector_id=det.detector_id,
                ),
                tags=["software", "ast", "exception_handling"],
            )
            occs = [
                PatternOccurrence(
                    pattern_id=pat_id,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    location=loc,
                    match_score=1.0,
                )
                for loc in broad_except_locs
            ]
            evi = EvidenceBundle(
                pattern_id=pat_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                split_name="discovery",
                sample_count=max(1, len(asts)),
                positive_matches=len(broad_except_locs),
                methodology="python_ast_walk",
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, initial_evidence=evi, detector=det))

        if nested_loop_locs:
            pat_id = new_pattern_id("VP-AST")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name="Nested iteration AST pattern",
                description=f"Detected {len(nested_loop_locs)} nested loop structures.",
                pattern_family=PatternFamily.SOFTWARE,
                pattern_type="ast_nested_loop",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure="Loop(For|While) -> Loop(For|While)",
                    entities=["Loop"],
                ),
                context=ContextSpec(domain=dataset.domain, modality=Modality.CODE),
                representations=RepresentationBundle(
                    symbolic={"ast_node": "For|While", "nested": True},
                    numerical_features={"count": float(len(nested_loop_locs))},
                    detector_id=det.detector_id,
                ),
                tags=["software", "ast", "complexity"],
            )
            occs = [
                PatternOccurrence(
                    pattern_id=pat_id,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    location=loc,
                    match_score=1.0,
                )
                for loc in nested_loop_locs
            ]
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, detector=det))

        # Import dependency cycles
        cycles = list(nx.simple_cycles(dep_graph))
        if cycles:
            pat_id = new_pattern_id("VP-DEP")
            cyc_strs = [" -> ".join(c + [c[0]]) for c in cycles[:5]]
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Circular module dependency pattern ({len(cycles)} cycles)",
                description=f"Detected circular import cycle(s): {'; '.join(cyc_strs)}.",
                pattern_family=PatternFamily.SOFTWARE,
                pattern_type="dependency_cycle",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure=cyc_strs[0],
                    sequences=[c + [c[0]] for c in cycles[:5]],
                ),
                context=ContextSpec(domain=dataset.domain, modality=Modality.CODE),
                representations=RepresentationBundle(
                    graph={"cycles": cycles[:5]},
                    numerical_features={"cycle_count": float(len(cycles))},
                    detector_id=det.detector_id,
                ),
                tags=["software", "architecture", "dependency_cycle"],
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        # Multi-language AST parsing via optional tree-sitter (with lightweight fallback for JS/TS/C#)
        ts_langs = {".js": "javascript", ".ts": "typescript", ".cs": "c_sharp"}
        for fname, code_txt in sources.items():
            ext = "." + fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
            if ext in ts_langs:
                root_type = "program"
                child_cnt = 0
                backend = "lightweight_fallback"
                try:
                    from tree_sitter_language_pack import get_parser  # type: ignore

                    parser = get_parser(ts_langs[ext])
                    tree = parser.parse(code_txt.encode("utf-8"))
                    root_type = tree.root_node.type
                    child_cnt = int(tree.root_node.child_count)
                    backend = "tree_sitter"
                except (ImportError, KeyError, RuntimeError):
                    import re

                    decls = re.findall(r"\b(?:function|class|interface|export|const|let)\b", code_txt)
                    child_cnt = len(decls)

                pat_id = new_pattern_id("VP-TSAST")
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Multi-language {ts_langs[ext]} AST structure ({fname})",
                    description=f"Parsed {ts_langs[ext]} structure ({backend}) root '{root_type}' with {child_cnt} top-level declarations.",
                    pattern_family=PatternFamily.SOFTWARE,
                    pattern_type="multilang_ast_structure",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(abstract_structure=f"ast({ts_langs[ext]}:{root_type})"),
                    context=ContextSpec(domain=dataset.domain, modality=Modality.CODE),
                    representations=RepresentationBundle(
                        symbolic={"language": ts_langs[ext], "root_type": root_type, "backend": backend},
                        numerical_features={"top_level_children": float(child_cnt)},
                        detector_id=det.detector_id,
                    ),
                    tags=["software", "multilang_ast", ts_langs[ext]],
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        return candidates
