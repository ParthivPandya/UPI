"""Concrete PatternDetector plugins for Temporal, Statistical, Sequential, Structural/Graph, Semantic, Software AST, and Multimodal patterns."""

from __future__ import annotations

import ast
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from veripattern.core.models import Modality, PatternDefinition, PatternFamily, PatternOccurrence
from veripattern.detectors.base import PatternDetector
from veripattern.ingestion.engine import DatasetBundle


def _extract_feature_matrix(X: Any, attrs: list[str] | None = None) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        if attrs and all(a in X.columns for a in attrs):
            return X[attrs].to_numpy(dtype=float)
        num = X.select_dtypes(include=[np.number])
        return num.to_numpy(dtype=float)
    arr = np.asarray(X, dtype=float)
    return arr if arr.ndim == 2 else arr.reshape(len(arr), -1)


class TemporalPatternDetector(PatternDetector):
    """Detects recurring z-normalized motifs, discords, and periodicity signals in 1D, multi-D, or windowed series."""

    detector_name = "veripattern.detector.temporal.v1"
    supported_families = (PatternFamily.TEMPORAL,)
    supported_modalities = (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO)

    def __init__(self) -> None:
        self.last_input_mode: str = "uninitialized"

    @staticmethod
    def _window_similarity_series(series: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Compute causal sliding-window motif similarity for a 1D time series -> (N, 1)."""
        n = len(series)
        w = len(ref)
        out = np.zeros((n, 1), dtype=float)
        for t in range(w - 1, n):
            win = series[t - w + 1 : t + 1]
            std = float(np.std(win))
            zw = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
            out[t, 0] = 1.0 / (1.0 + float(np.linalg.norm(zw - ref)))
        return out

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        temp = pattern.representations.temporal or {}
        shape = temp.get("shape_vector") or temp.get("centroid")
        raw_arr = np.asarray(X, dtype=float)

        # 1. Explicit 1D continuous time-series path -> causal sliding window similarity (N, 1)
        if raw_arr.ndim == 1:
            self.last_input_mode = "1d_continuous_sliding"
            if isinstance(shape, list) and len(shape) >= 4 and len(raw_arr) >= len(shape):
                return self._window_similarity_series(raw_arr, np.asarray(shape, dtype=float))
            period = temp.get("period")
            if isinstance(period, (int, float)) and period > 1 and len(raw_arr) > round(float(period)):
                p_int = round(float(period))
                out = np.zeros((len(raw_arr), 1), dtype=float)
                win_len = max(p_int * 2, 8)
                for t in range(win_len - 1, len(raw_arr)):
                    seg = raw_arr[t - win_len + 1 : t + 1]
                    if np.std(seg[:-p_int]) > 1e-8 and np.std(seg[p_int:]) > 1e-8:
                        c = float(np.corrcoef(seg[:-p_int], seg[p_int:])[0, 1])
                        out[t, 0] = c if np.isfinite(c) else 0.0
                return out
            # Deterministic sliding energy fallback
            return np.abs(raw_arr).reshape(-1, 1)

        arr = _extract_feature_matrix(X)
        if isinstance(shape, list) and len(shape) >= 4:
            ref = np.asarray(shape, dtype=float)
            w = len(ref)
            # 2. Pre-windowed matrix (n_windows, >=w) -> per-window best match (e.g., walk-forward CV)
            if arr.shape[1] >= w:
                self.last_input_mode = "windowed_2d_rows"
                feats = []
                for row in arr:
                    best = np.inf
                    for i in range(len(row) - w + 1):
                        win = row[i : i + w]
                        std = float(np.std(win))
                        zw = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
                        best = min(best, float(np.linalg.norm(zw - ref)))
                    feats.append(1.0 / (1.0 + best))
                return np.asarray(feats, dtype=float).reshape(-1, 1)
            # 3. Multivariate continuous series (N, C) with C < w -> causal sliding across channel 0
            if arr.shape[0] >= w:
                self.last_input_mode = "multivariate_continuous_sliding"
                return self._window_similarity_series(arr[:, 0], ref)

        period = temp.get("period")
        if isinstance(period, (int, float)) and period > 1 and arr.shape[1] >= round(float(period)):
            p_int = round(float(period))
            self.last_input_mode = "windowed_2d_periodic"
            feats = []
            for row in arr:
                if len(row) > p_int and np.std(row[:-p_int]) > 1e-8 and np.std(row[p_int:]) > 1e-8:
                    lag_corr = float(np.corrcoef(row[:-p_int], row[p_int:])[0, 1])
                else:
                    lag_corr = 0.0
                feats.append(lag_corr if np.isfinite(lag_corr) else 0.0)
            return np.asarray(feats, dtype=float).reshape(-1, 1)

        self.last_input_mode = "summary_fallback"
        means = np.mean(arr, axis=1, keepdims=True)
        stds = np.std(arr, axis=1, keepdims=True)
        return np.hstack([means, stds])

    def explain(self, pattern: PatternDefinition, X: Any) -> list[str]:
        return [
            f"TemporalPatternDetector@{self.version} mode='{self.last_input_mode}' for '{pattern.pattern_id}'."
        ]

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        data = dataset.data
        shape = (pattern.representations.temporal or {}).get("shape_vector")
        if not (isinstance(data, np.ndarray) and isinstance(shape, list) and len(shape) >= 4):
            return []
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
            score = 1.0 / (1.0 + float(np.linalg.norm(zw - ref)))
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


class StatisticalPatternDetector(PatternDetector):
    """Generates statistical association interaction/residual terms or regime/anomaly distance features."""

    detector_name = "veripattern.detector.statistical.v1"
    supported_families = (PatternFamily.STATISTICAL,)
    supported_modalities = (Modality.TABULAR, Modality.NUMERICAL)

    def __init__(self) -> None:
        self._col_mean: np.ndarray | None = None
        self._col_std: np.ndarray | None = None

    def fit(self, pattern: PatternDefinition, X: Any, y: Any = None) -> StatisticalPatternDetector:
        mat = _extract_feature_matrix(X)
        if len(mat) > 0:
            self._col_mean = np.nanmean(mat, axis=0)
            stds = np.nanstd(mat, axis=0)
            self._col_std = np.where(stds > 1e-8, stds, 1.0)
        return self

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        mat = _extract_feature_matrix(X)
        n = len(mat)
        cols_out: list[np.ndarray] = []

        # 1. Bivariate association interaction & standardized residual conformance
        if pattern.pattern_type == "bivariate_association" and mat.shape[1] >= 2:
            if isinstance(X, pd.DataFrame) and len(pattern.structure.attributes) >= 2:
                a, b = pattern.structure.attributes[:2]
                if a in X.columns and b in X.columns:
                    xa = X[a].to_numpy(dtype=float)
                    xb = X[b].to_numpy(dtype=float)
                    i1, i2 = 0, 1
                    mat_pair = np.column_stack([xa, xb])
                else:
                    mat_pair = mat[:, :2]
                    i1, i2 = 0, 1
            else:
                mat_pair = mat[:, :2]
                i1, i2 = 0, 1

            m = self._col_mean[[i1, i2]] if self._col_mean is not None and len(self._col_mean) > max(i1, i2) else np.nanmean(mat_pair, axis=0)
            s = self._col_std[[i1, i2]] if self._col_std is not None and len(self._col_std) > max(i1, i2) else np.maximum(1e-8, np.nanstd(mat_pair, axis=0))
            z1 = (mat_pair[:, 0] - m[0]) / s[0]
            z2 = (mat_pair[:, 1] - m[1]) / s[1]
            interaction = (z1 * z2).reshape(n, 1)
            concordance = np.exp(-0.5 * (z1 - z2) ** 2).reshape(n, 1)
            cols_out.extend([interaction, concordance])

        # 2. Numerical centroid distance (regimes / anomalies) aligned by available columns
        num_feats = pattern.representations.numerical_features or {}
        if num_feats:
            vals = [float(v) for k, v in num_feats.items() if k not in ("pearson_r", "spearman_rho", "raw_p_value", "adjusted_p_value", "p_value") and np.isfinite(float(v))]
            if vals:
                k = min(mat.shape[1], len(vals))
                ref = np.asarray(vals[:k], dtype=float)
                dists = np.linalg.norm(np.nan_to_num(mat[:, :k], nan=0.0) - ref, axis=1, keepdims=True)
                cols_out.append(1.0 / (1.0 + dists))

        if not cols_out and mat.shape[1] >= 1:
            norm_mag = np.linalg.norm(np.nan_to_num(mat, nan=0.0), axis=1, keepdims=True)
            cols_out.append(1.0 / (1.0 + norm_mag))

        return np.hstack(cols_out)

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        data = dataset.data
        if isinstance(data, pd.DataFrame) and pattern.pattern_type == "bivariate_association":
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
        return []


class SequentialPatternDetector(PatternDetector):
    """Detects ordered event subsequences, n-gram state transitions, and encoded sequence conformance."""

    detector_name = "veripattern.detector.sequential.v1"
    supported_families = (PatternFamily.SEQUENTIAL,)
    supported_modalities = (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS, Modality.TABULAR)

    def __init__(self) -> None:
        self.last_matching_mode: str = "uninitialized"

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        seqs = pattern.structure.sequences or []
        if isinstance(X, list) and seqs:
            self.last_matching_mode = "symbolic_subsequence_and_transition"
            target = seqs[0]
            k = len(target)
            bigrams = {(target[i], target[i + 1]) for i in range(max(0, k - 1))}
            feats = []
            for item in X:
                seq = list(item) if isinstance(item, (list, tuple)) else str(item).split()
                exact = 0.0
                for i in range(max(0, len(seq) - k + 1)):
                    if seq[i : i + k] == target:
                        exact = 1.0
                        break
                seq_bigrams = {(seq[i], seq[i + 1]) for i in range(max(0, len(seq) - 1))}
                trans_rate = len(seq_bigrams & bigrams) / max(1, len(bigrams)) if bigrams else 0.0
                overlap = len(set(seq) & set(target)) / max(1, len(target))
                feats.append([exact, trans_rate, overlap])
            return np.asarray(feats, dtype=float)

        mat = _extract_feature_matrix(X)
        tok_map = (pattern.representations.symbolic or {}).get("token_to_id")
        if seqs and isinstance(tok_map, dict) and all(str(t) in tok_map for t in seqs[0]):
            self.last_matching_mode = "encoded_subsequence_match"
            t_ids = [float(tok_map[str(t)]) for t in seqs[0]]
            k = len(t_ids)
            feats_enc = []
            for row in mat:
                exact = 0.0
                for i in range(max(0, len(row) - k + 1)):
                    if np.allclose(row[i : i + k], t_ids):
                        exact = 1.0
                        break
                feats_enc.append([exact])
            return np.asarray(feats_enc, dtype=float)

        self.last_matching_mode = "numeric_transition_proxy"
        if seqs and mat.shape[1] >= 2:
            diffs = np.diff(mat, axis=1)
            pos_ratio = np.mean(diffs > 0, axis=1, keepdims=True)
            step_mag = np.mean(np.abs(diffs), axis=1, keepdims=True)
            return np.hstack([pos_ratio, step_mag])
        return np.ones((len(mat), 1), dtype=float)

    def explain(self, pattern: PatternDefinition, X: Any) -> list[str]:
        return [
            f"SequentialPatternDetector@{self.version} matching_mode='{self.last_matching_mode}' for '{pattern.pattern_id}'."
        ]

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        data = dataset.data
        if not (isinstance(data, list) and pattern.structure.sequences):
            return []
        target = pattern.structure.sequences[0]
        k = len(target)
        occs: list[PatternOccurrence] = []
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


class GraphPatternDetector(PatternDetector):
    """Detects graph triangle motifs, structural hubs, and network structural density."""

    detector_name = "veripattern.detector.graph.v1"
    supported_families = (PatternFamily.STRUCTURAL,)
    supported_modalities = (Modality.GRAPH, Modality.TABULAR)

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        if isinstance(X, nx.Graph):
            undir = X.to_undirected() if X.is_directed() else X
            trans = float(nx.transitivity(undir)) if undir.number_of_nodes() >= 3 else 0.0
            degs = [d for _, d in undir.degree()]
            max_deg = float(max(degs)) / max(1, undir.number_of_nodes() - 1) if degs else 0.0
            return np.asarray([[trans, max_deg]], dtype=float)
        mat = _extract_feature_matrix(X)
        # Treat feature rows as node/neighborhood connection descriptors
        l1 = np.mean(np.abs(mat), axis=1, keepdims=True)
        sparsity = np.mean(mat != 0, axis=1, keepdims=True)
        return np.hstack([l1, sparsity])

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        data = dataset.data
        if not (isinstance(data, nx.Graph) and pattern.pattern_type == "triangle_motif"):
            return []
        undir = data.to_undirected() if data.is_directed() else data
        tri_nodes = [str(n) for n, cnt in nx.triangles(undir).items() if cnt > 0]
        if not tri_nodes:
            return []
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


class SemanticPatternDetector(PatternDetector):
    """Computes semantic concept/entity overlap (explicitly separated: lexical vs dense embedding)."""

    detector_name = "veripattern.detector.semantic.v1"
    supported_families = (PatternFamily.SEMANTIC,)
    supported_modalities = (Modality.TEXT, Modality.DOCUMENT, Modality.TABULAR)

    def __init__(self) -> None:
        self.last_matching_mode: str = "uninitialized"

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        terms = {t.lower() for t in (pattern.structure.entities + pattern.tags)}
        if isinstance(X, list):
            self.last_matching_mode = "lexical_token_overlap"
            feats = []
            for doc in X:
                words = set(str(doc).lower().split())
                jac = len(words & terms) / max(1, len(terms)) if terms else 0.0
                feats.append([jac, float(len(words & terms))])
            return np.asarray(feats, dtype=float)
        mat = _extract_feature_matrix(X)
        emb = pattern.representations.embedding
        if isinstance(emb, list) and len(emb) == mat.shape[1]:
            self.last_matching_mode = "embedding_cosine_similarity"
            ref = np.asarray(emb, dtype=float)
            ref_norm = max(1e-8, float(np.linalg.norm(ref)))
            row_norms = np.maximum(1e-8, np.linalg.norm(mat, axis=1, keepdims=True))
            cos = (mat @ ref.reshape(-1, 1)) / (row_norms * ref_norm)
            return cos
        self.last_matching_mode = "numeric_mean_fallback"
        return np.mean(mat, axis=1, keepdims=True)

    def explain(self, pattern: PatternDefinition, X: Any) -> list[str]:
        note = (
            "Lexical word overlap only (NOT dense semantic embedding equivalence)."
            if "lexical" in self.last_matching_mode
            else f"Mode '{self.last_matching_mode}'."
        )
        return [f"SemanticPatternDetector@{self.version}: {note}"]

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        if not (isinstance(dataset.data, list) and pattern.structure.entities):
            return []
        terms = [t.lower() for t in pattern.structure.entities]
        occs: list[PatternOccurrence] = []
        for idx, doc in enumerate(dataset.data):
            if isinstance(doc, str) and all(t in doc.lower() for t in terms):
                occs.append(
                    PatternOccurrence(
                        pattern_id=pattern.pattern_id,
                        pattern_version=pattern.version,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"document_index": idx},
                        match_score=1.0,
                    )
                )
        return occs


class SoftwareASTPatternDetector(PatternDetector):
    """Matches Python AST structural anti-patterns (nested loops, broad excepts, structural code metrics)."""

    detector_name = "veripattern.detector.software_ast.v1"
    supported_families = (PatternFamily.SOFTWARE,)
    supported_modalities = (Modality.CODE, Modality.TABULAR)

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        if isinstance(X, list):
            feats = []
            for code_str in X:
                try:
                    tree = ast.parse(str(code_str))
                    broad = sum(
                        1
                        for n in ast.walk(tree)
                        if isinstance(n, ast.ExceptHandler)
                        and (n.type is None or (isinstance(n.type, ast.Name) and n.type.id == "Exception"))
                    )
                    nested = sum(
                        1
                        for n in ast.walk(tree)
                        if isinstance(n, (ast.For, ast.While))
                        and any(
                            isinstance(s, (ast.For, ast.While))
                            for c in ast.iter_child_nodes(n)
                            for s in ast.walk(c)
                        )
                    )
                    feats.append([float(broad), float(nested)])
                except SyntaxError:
                    feats.append([0.0, 0.0])
            return np.asarray(feats, dtype=float)
        mat = _extract_feature_matrix(X)
        return np.mean(mat, axis=1, keepdims=True)

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        data = dataset.data
        ptype = pattern.pattern_type
        if not (isinstance(data, dict) and "asts" in data and ptype in ("ast_broad_except", "ast_nested_loop")):
            return []
        occs: list[PatternOccurrence] = []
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


class MultimodalPatternDetector(PatternDetector):
    """Lightweight multimodal / spatial descriptor detector."""

    detector_name = "veripattern.detector.multimodal.v1"
    supported_families = (PatternFamily.MULTIMODAL,)
    supported_modalities = (Modality.IMAGE, Modality.VIDEO, Modality.SPATIAL, Modality.MULTIMODAL, Modality.TABULAR)

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        mat = _extract_feature_matrix(X)
        ref = list((pattern.representations.numerical_features or {}).values())
        if ref and mat.shape[1] >= 1:
            k = min(mat.shape[1], len(ref))
            dists = np.linalg.norm(np.nan_to_num(mat[:, :k], nan=0.0) - np.asarray(ref[:k], dtype=float), axis=1, keepdims=True)
            return 1.0 / (1.0 + dists)
        return np.linalg.norm(np.nan_to_num(mat, nan=0.0), axis=1, keepdims=True)
