"""Executable OccurrenceScanner for finding occurrences of registered patterns in new datasets."""

from __future__ import annotations

import ast

import networkx as nx
import numpy as np
import pandas as pd

from upi.core.models import PatternDefinition, PatternOccurrence
from upi.ingestion.engine import DatasetBundle


class OccurrenceScanner:
    """Executes pattern detectors over unseen DatasetBundles to emit PatternOccurrence records."""

    def find_occurrences(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        ptype = pattern.pattern_type
        data = dataset.data

        if isinstance(data, pd.DataFrame) and ptype == "bivariate_association":
            attrs = pattern.structure.attributes
            if len(attrs) >= 2 and attrs[0] in data.columns and attrs[1] in data.columns:
                x = data[attrs[0]].to_numpy(dtype=float)
                y = data[attrs[1]].to_numpy(dtype=float)
                if len(x) >= 3 and np.std(x) > 0 and np.std(y) > 0:
                    r = float(np.corrcoef(x, y)[0, 1])
                    return [
                        PatternOccurrence(
                            pattern_id=pattern.pattern_id,
                            pattern_version=pattern.version,
                            dataset_id=dataset.dataset_id,
                            dataset_hash=dataset.dataset_hash,
                            location={"columns": attrs[:2], "n_rows": len(data)},
                            match_score=min(1.0, abs(r)),
                        )
                    ]

        if isinstance(data, np.ndarray) and pattern.representations.temporal:
            shape = pattern.representations.temporal.get("shape_vector")
            if isinstance(shape, list) and len(shape) >= 4:
                arr = data[:, 0] if data.ndim > 1 else data
                w = len(shape)
                ref = np.asarray(shape, dtype=float)
                occs: list[PatternOccurrence] = []
                last_idx = -w
                for i in range(len(arr) - w + 1):
                    if i - last_idx < w:
                        continue
                    win = arr[i : i + w]
                    std = float(np.std(win))
                    zw = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
                    d = float(np.linalg.norm(zw - ref))
                    score = 1.0 / (1.0 + d)
                    if score >= 0.45:
                        occs.append(
                            PatternOccurrence(
                                pattern_id=pattern.pattern_id,
                                pattern_version=pattern.version,
                                dataset_id=dataset.dataset_id,
                                dataset_hash=dataset.dataset_hash,
                                location={"start_index": i, "end_index": i + w},
                                match_score=round(score, 4),
                            )
                        )
                        last_idx = i
                return occs

        if isinstance(data, list) and pattern.structure.sequences:
            target = pattern.structure.sequences[0]
            k = len(target)
            occs = []
            for s_idx, seq in enumerate(data):
                if isinstance(seq, list):
                    for i in range(len(seq) - k + 1):
                        if seq[i : i + k] == target:
                            occs.append(
                                PatternOccurrence(
                                    pattern_id=pattern.pattern_id,
                                    pattern_version=pattern.version,
                                    dataset_id=dataset.dataset_id,
                                    dataset_hash=dataset.dataset_hash,
                                    location={"sequence_index": s_idx, "offset": i},
                                    match_score=1.0,
                                )
                            )
                            break
            return occs

        if isinstance(data, nx.Graph) and ptype == "triangle_motif":
            undir = data.to_undirected() if data.is_directed() else data
            tri_nodes = [str(n) for n, cnt in nx.triangles(undir).items() if cnt > 0]
            if tri_nodes:
                return [
                    PatternOccurrence(
                        pattern_id=pattern.pattern_id,
                        pattern_version=pattern.version,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"nodes": tri_nodes[:25]},
                        match_score=1.0,
                    )
                ]

        if isinstance(data, dict) and "asts" in data and ptype in ("ast_broad_except", "ast_nested_loop"):
            occs = []
            for fname, tree in data["asts"].items():
                for node in ast.walk(tree):
                    hit = False
                    if ptype == "ast_broad_except" and isinstance(node, ast.ExceptHandler):
                        hit = node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
                    elif ptype == "ast_nested_loop" and isinstance(node, (ast.For, ast.While)):
                        hit = any(
                            isinstance(sub, (ast.For, ast.While))
                            for ch in ast.iter_child_nodes(node)
                            for sub in ast.walk(ch)
                        )
                    if hit:
                        occs.append(
                            PatternOccurrence(
                                pattern_id=pattern.pattern_id,
                                pattern_version=pattern.version,
                                dataset_id=dataset.dataset_id,
                                dataset_hash=dataset.dataset_hash,
                                location={"file": fname, "line": getattr(node, "lineno", 0)},
                                match_score=1.0,
                            )
                        )
            return occs

        return []
