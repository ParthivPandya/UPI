"""Example 5: Streaming Micro-Batch Discovery & Continuous Drift Monitoring."""

from __future__ import annotations

import numpy as np

from veripattern import Modality, PatternEngine
from veripattern.adapters.stream_and_ts import OptionalRiverDriftAdapter


def main() -> None:
    eng = PatternEngine()
    events = [
        ["connect", "auth", "query"],
        ["connect", "auth", "query"],
        ["connect", "timeout", "retry"],
        ["connect", "auth", "query"],
    ]
    batches = eng.ingestion.ingest_stream(iter(events), batch_size=2, modality=Modality.SEQUENTIAL, domain="api_stream")
    for idx, cands in enumerate(eng.discovery.discover_stream(batches, storage=eng.storage, min_support=0.5)):
        print(f"Stream batch {idx}: discovered {len(cands)} patterns")

    # Drift check across incoming sensor stream
    drift = OptionalRiverDriftAdapter()
    print("Stream drift backend:", drift.backend)
    rng = np.random.default_rng(1)
    for val in np.concatenate([rng.normal(0, 0.2, 20), rng.normal(5.0, 0.2, 20)]):
        if drift.update(float(val)):
            print("Drift detected at sample value:", round(float(val), 3))
            break


if __name__ == "__main__":
    main()
