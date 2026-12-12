# Pattern Evolution & Drift

`PatternEvolutionEngine` (`upi.evolution.engine`) preserves immutable `PatternVersion` snapshots and `PatternRelationship` lineage across:
- `update`, `split`, `merge`, `specialize`, `generalize`, `retire`, `revive`.

`DriftMonitor` (`upi.drift.monitor`) provides two-sample Kolmogorov-Smirnov input distribution drift (`detect_input_drift`), frequency drift (`detect_frequency_drift`), and catastrophic-forgetting regression checks (`check_regression`).
