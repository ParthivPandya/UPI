"""Example 4: Integrating UPI Patterns with Scikit-learn, PyTorch, and MLflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from veripattern import Modality, PatternEngine
from veripattern.adapters import UPIPatternFeatureTransformer, log_pattern_to_mlflow, to_pytorch_tensor


def main() -> None:
    rng = np.random.default_rng(42)
    eng = PatternEngine()

    X = rng.normal(0, 1, size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])

    ds = eng.ingest(df, modality=Modality.TABULAR, domain="ml_demo")
    cands = eng.discover(ds, algorithms=["statistical"])
    pats = [c.pattern for c in cands]
    for c in cands:
        eng.register(c)

    # 1. Scikit-learn Pipeline integration
    pipe = Pipeline([
        ("upi_features", UPIPatternFeatureTransformer(pats)),
        ("clf", RandomForestClassifier(n_estimators=20, random_state=42)),
    ])
    pipe.fit(X, y)
    print("Scikit-learn pipeline accuracy (train):", pipe.score(X, y))

    # 2. PyTorch tensor export
    tensor = to_pytorch_tensor(pats)
    print("PyTorch tensor shape:", tuple(tensor.shape))

    # 3. MLflow payload formatting
    if pats:
        print("MLflow log payload:", log_pattern_to_mlflow(pats[0]))


if __name__ == "__main__":
    main()
