"""External ML ecosystem integration adapters (Scikit-learn, PyTorch, MLflow, River, STUMPY)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from upi.core.models import PatternDefinition
from upi.transfer.engine import TransferabilityEngine


class UPIPatternFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that augments feature matrices X
    with similarity scores to validated UPI patterns.
    """

    def __init__(self, patterns: list[PatternDefinition]) -> None:
        self.patterns = patterns
        self._transfer = TransferabilityEngine()

    def fit(self, X: np.ndarray, y: Any = None) -> UPIPatternFeatureTransformer:
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        cols = [arr]
        for pat in self.patterns:
            cols.append(self._transfer._default_pattern_feature(arr, pat))
        return np.hstack(cols)


def to_pytorch_tensor(patterns: list[PatternDefinition]) -> Any:
    """Convert numerical feature signatures of patterns into a PyTorch tensor (optional torch dependency)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("to_pytorch_tensor requires `pip install upi-engine[ml]`.") from exc

    vecs = []
    max_len = 0
    for p in patterns:
        feats = list((p.representations.numerical_features or {}).values())
        max_len = max(max_len, len(feats))
        vecs.append(feats)
    if max_len == 0:
        return torch.zeros((len(patterns), 1), dtype=torch.float32)
    padded = [v + [0.0] * (max_len - len(v)) for v in vecs]
    return torch.tensor(padded, dtype=torch.float32)


def log_pattern_to_mlflow(pattern: PatternDefinition, mlflow_client: Any = None) -> dict[str, Any]:
    """Export pattern metadata & metrics in MLflow-compatible format (logs if mlflow_client is provided)."""
    payload = {
        "params": {
            "pattern_id": pattern.pattern_id,
            "pattern_family": pattern.pattern_family.value,
            "domain": pattern.context.domain,
            "algorithm_id": pattern.algorithm_id,
        },
        "metrics": {
            k: float(v)
            for k, v in (pattern.representations.numerical_features or {}).items()
            if isinstance(v, (int, float))
        },
        "tags": {"verification_state": pattern.lifecycle.verification_state.value},
    }
    if mlflow_client is not None:
        mlflow_client.log_params(payload["params"])
        if payload["metrics"]:
            mlflow_client.log_metrics(payload["metrics"])
    return payload
