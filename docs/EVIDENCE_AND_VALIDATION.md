# Evidence and Validation Engine

UPI separates discovery from verification. Occurrence count alone **never** promotes a pattern to `VERIFIED`.

## Supported Evidence & Statistical Gates
- **Polarities:** `positive`, `negative`, `boundary`, `contradictory`.
- **Tests:** Bootstrap 95% CIs, permutation p-values, Benjamini-Hochberg FDR (`benjamini_hochberg`), sensitivity perturbation stability, and linear residual coverage calibration.
- **Leakage & Bias Guards:** Blocks `VERIFIED` when evaluated only on the discovery dataset (`no_same_dataset_only`), when duplicate rows exceed 25%, or when negative/contradictory ratio exceeds 40%.
- **12 Independent Confidence Dimensions:** Stored in `ConfidenceDimensions` with `calculation_notes`; unmeasured dimensions remain `None`.
