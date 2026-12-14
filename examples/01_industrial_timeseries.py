"""Example 1: End-to-End 17-step UPI workflow on Industrial Vibration Time Series."""

import numpy as np

from veripattern import Modality, PatternEngine


def main() -> None:
    rng = np.random.default_rng(42)
    engine = PatternEngine()

    # 1. Ingest industrial sensor time series
    signal = rng.normal(0, 0.15, 160)
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    for pos in (20, 65, 115):
        signal[pos : pos + 16] += motif

    ds1 = engine.ingest(signal, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="pump-sensor-1")

    # 2. Discover patterns automatically
    candidates = engine.discover(ds1, algorithms=["temporal"], window_size=16)
    for c in candidates:
        engine.register(c)

    # 3. Evaluate on independent dataset
    val_signal = rng.normal(0, 0.15, 120)
    val_signal[30:46] += motif
    val_signal[80:96] += motif
    ds2 = engine.ingest(val_signal, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="pump-sensor-2")

    for c in candidates:
        rec = engine.evaluate(
            c,
            dataset=ds2,
            is_independent_replication=True,
            source_id="plant_b_pump_line",
            cohort_id="pump_cohort_2",
            independence_method="verified_cohort",
        )
        print(f"{c.pattern.pattern_id} | {c.pattern.name} | state={c.pattern.lifecycle.verification_state.value} | eligible={rec.is_eligible}")


if __name__ == "__main__":
    main()
