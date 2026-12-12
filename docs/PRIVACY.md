# Privacy Policy & Federated Aggregation

- **Visibility Tiers:** `public`, `organization`, `private`, `confidential_evidence`.
- **PII Redaction:** `UniversalIngestionEngine(..., redact_pii=True)` masks emails, SSNs, IPs, and phone numbers before hashing or storage.
- **Differential Privacy:** `upi.privacy.dp` implements Laplace noise (`laplace_count`, `laplace_rate`) with explicit `PrivacyBudget` epsilon accounting.
- **Federated Coordination:** `FederatedPatternCoordinator` aggregates DP-protected counts across organizations without exchanging raw datasets.
- **Honest Limitations:** Sharing structural/statistical signatures from very small cohorts can still carry re-identification risk unless DP and minimum cohort thresholds are enforced.
