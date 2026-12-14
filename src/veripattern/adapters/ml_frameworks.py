"""Tested ML ecosystem adapters: XGBoost, LightGBM, PyTorch MLP, Polars/Arrow conversion, and workflow hooks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.pipeline import Pipeline

from veripattern.adapters.integrations import VeriPatternPatternFeatureTransformer
from veripattern.core.models import PatternDefinition


class XGBoostPatternAdapter:
    """Optional XGBoost estimator & pipeline builder keeping model weights separate from Pattern knowledge."""

    @staticmethod
    def is_available() -> bool:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    def default_estimator(*, is_clf: bool = True, random_state: int = 42, **kwargs: Any) -> Any:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError("XGBoost adapter requires `pip install xgboost` or `veripattern[gbdt]`.") from exc
        if is_clf:
            return xgb.XGBClassifier(
                n_estimators=kwargs.pop("n_estimators", 50),
                max_depth=kwargs.pop("max_depth", 4),
                learning_rate=kwargs.pop("learning_rate", 0.1),
                eval_metric=kwargs.pop("eval_metric", "logloss"),
                random_state=random_state,
                n_jobs=kwargs.pop("n_jobs", 1),
                **kwargs,
            )
        return xgb.XGBRegressor(
            n_estimators=kwargs.pop("n_estimators", 50),
            max_depth=kwargs.pop("max_depth", 4),
            learning_rate=kwargs.pop("learning_rate", 0.1),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", 1),
            **kwargs,
        )

    @classmethod
    def build_pipeline(
        cls,
        patterns: list[PatternDefinition],
        *,
        is_clf: bool = True,
        random_state: int = 42,
        **xgb_kwargs: Any,
    ) -> Pipeline:
        return Pipeline(
            [
                ("veripattern_features", VeriPatternPatternFeatureTransformer(patterns)),
                ("xgb", cls.default_estimator(is_clf=is_clf, random_state=random_state, **xgb_kwargs)),
            ]
        )


class LightGBMPatternAdapter:
    """Optional LightGBM estimator & pipeline builder for tabular pattern validation."""

    @staticmethod
    def is_available() -> bool:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    def default_estimator(*, is_clf: bool = True, random_state: int = 42, **kwargs: Any) -> Any:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("LightGBM adapter requires `pip install lightgbm` or `veripattern[gbdt]`.") from exc
        if is_clf:
            return lgb.LGBMClassifier(
                n_estimators=kwargs.pop("n_estimators", 50),
                learning_rate=kwargs.pop("learning_rate", 0.1),
                verbose=kwargs.pop("verbose", -1),
                random_state=random_state,
                n_jobs=kwargs.pop("n_jobs", 1),
                **kwargs,
            )
        return lgb.LGBMRegressor(
            n_estimators=kwargs.pop("n_estimators", 50),
            learning_rate=kwargs.pop("learning_rate", 0.1),
            verbose=kwargs.pop("verbose", -1),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", 1),
            **kwargs,
        )

    @classmethod
    def build_pipeline(
        cls,
        patterns: list[PatternDefinition],
        *,
        is_clf: bool = True,
        random_state: int = 42,
        **lgb_kwargs: Any,
    ) -> Pipeline:
        return Pipeline(
            [
                ("veripattern_features", VeriPatternPatternFeatureTransformer(patterns)),
                ("lgbm", cls.default_estimator(is_clf=is_clf, random_state=random_state, **lgb_kwargs)),
            ]
        )


class PyTorchTabularEstimator(BaseEstimator):
    """
    Lightweight scikit-learn compatible PyTorch MLP estimator operating inside VeriPattern CV folds.
    Keeps neural weights ephemeral per fold—never stored inside verified PatternDefinition objects.
    """

    def __init__(
        self,
        *,
        is_clf: bool = True,
        hidden_dim: int = 32,
        epochs: int = 40,
        lr: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.is_clf = is_clf
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def _ensure_torch(self) -> Any:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorchTabularEstimator requires `pip install torch` or `veripattern[ml]`.") from exc
        return torch

    def fit(self, X: np.ndarray, y: np.ndarray) -> PyTorchTabularEstimator:
        torch = self._ensure_torch()
        nn = torch.nn
        torch.manual_seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        n_in = X_arr.shape[1]

        if self.is_clf:
            self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
            n_out = len(self.classes_)
            y_tensor = torch.tensor(y_idx, dtype=torch.long)
            loss_fn = nn.CrossEntropyLoss()
        else:
            n_out = 1
            y_tensor = torch.tensor(np.asarray(y_raw, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
            loss_fn = nn.MSELoss()

        model = nn.Sequential(
            nn.Linear(n_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, n_out),
        )
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        x_tensor = torch.tensor(X_arr, dtype=torch.float32)
        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            preds = model(x_tensor)
            loss = loss_fn(preds, y_tensor)
            loss.backward()
            opt.step()
        model.eval()
        self._model_ = model
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_clf:
            raise AttributeError("predict_proba is only supported when is_clf=True.")
        torch = self._ensure_torch()
        with torch.no_grad():
            logits = self._model_(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return np.asarray(probs, dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.is_clf:
            probs = self.predict_proba(X)
            return self.classes_[np.argmax(probs, axis=1)]
        torch = self._ensure_torch()
        with torch.no_grad():
            out = self._model_(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)).cpu().numpy().ravel()
        return np.asarray(out, dtype=float)

    @property
    def _estimator_type(self) -> str:
        return "classifier" if self.is_clf else "regressor"


class PyTorchTabularClassifier(ClassifierMixin, PyTorchTabularEstimator):
    """Explicit sklearn-classifier variant of PyTorchTabularEstimator."""

    def __init__(self, *, hidden_dim: int = 32, epochs: int = 40, lr: float = 0.02, random_state: int = 42) -> None:
        super().__init__(is_clf=True, hidden_dim=hidden_dim, epochs=epochs, lr=lr, random_state=random_state)


class PyTorchTabularRegressor(RegressorMixin, PyTorchTabularEstimator):
    """Explicit sklearn-regressor variant of PyTorchTabularEstimator."""

    def __init__(self, *, hidden_dim: int = 32, epochs: int = 40, lr: float = 0.02, random_state: int = 42) -> None:
        super().__init__(is_clf=False, hidden_dim=hidden_dim, epochs=epochs, lr=lr, random_state=random_state)


def dataframe_to_pandas(obj: Any) -> pd.DataFrame:
    """Convert Pandas, Polars, or PyArrow Table cleanly to Pandas DataFrame without hard Polars dependency."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if hasattr(obj, "to_pandas"):
        return obj.to_pandas()
    if isinstance(obj, (dict, list)):
        return pd.DataFrame(obj)
    raise TypeError(f"Unsupported dataframe object type: {type(obj).__name__}")


def run_pipeline_validation_step(
    data: Any,
    *,
    target: str,
    domain: str = "pipeline_step",
    timestamp: str | None = None,
    validation: str = "auto",
    registry_db: str | None = None,
) -> dict[str, Any]:
    """Orchestrator-ready callable suitable for Airflow @task or Dagster @op steps."""
    from veripattern.analyze import analyze

    df = dataframe_to_pandas(data)
    rep = analyze(
        df,
        target=target,
        domain=domain,
        timestamp=timestamp,
        validation=validation,  # type: ignore[arg-type]
        registry_db=registry_db,
        experiment_name=f"pipeline-{domain}",
    )
    return rep.model_dump(mode="json")
