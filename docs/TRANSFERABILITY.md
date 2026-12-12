# Transferability & Negative-Transfer Detection

`TransferabilityEngine` (`upi.transfer.engine`) evaluates cross-domain reuse in two stages:
1. **Compatibility Check (`assess_compatibility`):** Checks domain, modality, and structural overlap.
2. **Controlled Experiment (`evaluate_transfer`):** Runs k-fold cross-validation comparing a target-domain baseline trained from scratch (`LogisticRegression` or `Ridge`) against the same model augmented with pattern-derived features.
   - `positive_transfer`: delta > +0.01
   - `neutral`: |delta| <= 0.01
   - `negative_transfer`: delta < -0.01 (`negative_transfer_detected=True`)
