"""Example 3: Structured Tabular & Graph Domain with Contradiction & PROV-O Export."""

import numpy as np
import pandas as pd

from veripattern import Modality, PatternEngine


def main() -> None:
    rng = np.random.default_rng(7)
    engine = PatternEngine()

    x = rng.normal(0, 1, 60)
    df = pd.DataFrame({"cpu_load": x, "response_ms": 2.5 * x + rng.normal(0, 0.2, 60)})
    ds = engine.ingest(df, modality=Modality.TABULAR, domain="cloud_telemetry", dataset_id="telemetry-1")

    cands = engine.discover(ds, algorithms=["statistical"])
    for c in cands:
        engine.register(c)
        print(f"[TAB] {c.pattern.pattern_id}: {c.pattern.name}")

    if cands:
        prov = engine.export_prov_o(cands[0].pattern.pattern_id)
        print("PROV-O keys:", list(prov.keys()))


if __name__ == "__main__":
    main()
