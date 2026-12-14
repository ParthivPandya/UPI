"""External ML ecosystem integration adapters (Scikit-learn, PyTorch, MLflow, River, STUMPY)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from veripattern.core.models import PatternDefinition
from veripattern.detectors.registry import DetectorRegistry


class VeriPatternTabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-safe Scikit-learn compatible preprocessor for raw/evaluation Datasets.
    Fits median imputation, missingness indicators, and StandardScaler STRICTLY on training folds
    so preprocessing parameters remain completely separate from Pattern Knowledge.
    """

    def __init__(self, *, scale: bool = True, add_missing_indicators: bool = True) -> None:
        self.scale = scale
        self.add_missing_indicators = add_missing_indicators

    def fit(self, X: np.ndarray, y: Any = None) -> VeriPatternTabularPreprocessor:
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=self.add_missing_indicators)
        imp_arr = self.imputer_.fit_transform(arr)
        self.scaler_: StandardScaler | None = None
        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(imp_arr)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "imputer_"])
        arr = np.asarray(X, dtype=float)
        out = self.imputer_.transform(arr)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        return np.asarray(out, dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "imputer_"])
        return self.imputer_.get_feature_names_out(input_features)


class VeriPatternPatternFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    First-class Scikit-learn compatible transformer that augments feature matrices X
    with detector features for validated UPI patterns and supports `get_feature_names_out()`.
    """

    def __init__(self, patterns: list[PatternDefinition], *, reduce_per_pattern: bool = True) -> None:
        self.patterns = patterns
        self.reduce_per_pattern = reduce_per_pattern

    def fit(self, X: np.ndarray, y: Any = None) -> VeriPatternPatternFeatureTransformer:
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        reg = DetectorRegistry()
        self._detectors_: list[Any] = []
        self._pat_col_counts_: list[int] = []
        for pat in self.patterns:
            det = reg.resolve(pat).fit(pat, arr, y)
            self._detectors_.append(det)
            sample = det.transform(pat, arr[: min(2, len(arr))]) if len(arr) > 0 else np.zeros((0, 1))
            cols_k = 1 if (self.reduce_per_pattern or sample.ndim == 1) else max(1, int(sample.shape[1]))
            self._pat_col_counts_.append(cols_k)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "_detectors_"])
        arr = np.asarray(X, dtype=float)
        cols = [arr]
        for pat, det in zip(self.patterns, self._detectors_):
            feat = np.asarray(det.transform(pat, arr), dtype=float)
            if feat.ndim == 1:
                feat = feat.reshape(-1, 1)
            if self.reduce_per_pattern and feat.shape[1] > 1:
                feat = np.mean(feat, axis=1, keepdims=True)
            cols.append(feat)
        return np.hstack(cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "_pat_col_counts_"])
        if input_features is not None:
            base_names = [str(f) for f in input_features]
        else:
            base_names = [f"x{i}" for i in range(self.n_features_in_)]
        pat_names: list[str] = []
        for pat, k in zip(self.patterns, self._pat_col_counts_):
            if k <= 1:
                pat_names.append(f"upi_{pat.pattern_id}")
            else:
                pat_names.extend(f"upi_{pat.pattern_id}_f{j}" for j in range(k))
        return np.asarray(base_names + pat_names, dtype=object)


def to_pytorch_tensor(patterns: list[PatternDefinition]) -> Any:
    """Convert numerical feature signatures of patterns into a PyTorch tensor (optional torch dependency)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("to_pytorch_tensor requires `pip install veripattern[ml]`.") from exc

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


# Backward-compatible aliases for pre-rebrand UPI imports
UPITabularPreprocessor = VeriPatternTabularPreprocessor
UPIPatternFeatureTransformer = VeriPatternPatternFeatureTransformer
