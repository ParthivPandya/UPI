"""Optional OpenML and Hugging Face Datasets ingestion adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from veripattern.core.models import Modality
from veripattern.ingestion.engine import DatasetBundle

if TYPE_CHECKING:
    from veripattern.sdk.engine import PatternEngine


def ingest_openml_dataset(
    engine: PatternEngine,
    dataset_id: int,
    *,
    domain: str | None = None,
    max_rows: int = 5000,
) -> DatasetBundle:
    """Ingest a tabular dataset from OpenML by numeric dataset ID (requires `openml` package)."""
    try:
        import openml  # type: ignore
    except ImportError as exc:
        raise ImportError("OpenML ingestion requires `pip install openml`.") from exc

    ds = openml.datasets.get_dataset(dataset_id)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    df = pd.DataFrame(X).head(max_rows)
    if y is not None:
        df["target"] = pd.Series(y).head(max_rows).values
    return engine.ingest(
        df,
        modality=Modality.TABULAR,
        domain=domain or f"openml_{dataset_id}",
        dataset_id=f"openml-{dataset_id}",
    )


def ingest_huggingface_dataset(
    engine: PatternEngine,
    repo_id: str,
    *,
    split: str = "train",
    revision: str = "main",
    modality: Modality | str = Modality.TABULAR,
    domain: str | None = None,
    max_rows: int = 5000,
) -> DatasetBundle:
    """Ingest a dataset from Hugging Face Hub with explicit revision pinning (requires `datasets` package)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError("Hugging Face dataset ingestion requires `pip install datasets`.") from exc

    hf_ds = load_dataset(repo_id, split=split, revision=revision)
    df = hf_ds.select(range(min(max_rows, len(hf_ds)))).to_pandas()
    return engine.ingest(
        df,
        modality=modality,
        domain=domain or repo_id.replace("/", "_"),
        dataset_id=f"hf-{repo_id.replace('/', '_')}-{split}",
    )
