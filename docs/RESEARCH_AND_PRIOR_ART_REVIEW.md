# Research and Prior-Art Review

## 1. Purpose

This document synthesizes the academic and engineering foundations informing UPI's architecture, ensuring we reuse proven mathematical and standards-based ideas while avoiding known failure modes.

## 2. Standards & Knowledge Representation

- **W3C RDF / OWL / SHACL:** RDF provides triple-based interoperability; OWL provides ontological hierarchy; SHACL provides declarative structural constraint validation. *UPI design takeaway:* Support JSON-LD and PROV-O-compatible export from the Universal Pattern Envelope, while keeping core runtime validation lightweight in Python/Pydantic/JSON Schema.
- **W3C PROV-O:** Models lineage via `Entity` (dataset, pattern, evaluation), `Activity` (discovery run, validation run), and `Agent` (algorithm, contributor) with `wasGeneratedBy`, `wasDerivedFrom`, and `wasAssociatedWith`. *UPI design takeaway:* Every `PatternDefinition`, `EvidenceBundle`, and `EvaluationRecord` carries explicit PROV-O-aligned provenance fields.
- **FAIR Principles (Findable, Accessible, Interoperable, Reusable):** Persistent globally unique pattern IDs, rich metadata envelopes, open schemas, and explicit licensing.

## 3. Neuro-Symbolic AI, Case-Based Reasoning & Vector Symbolic Architectures (VSA)

- **Case-Based Reasoning (CBR):** The RERI cycle (*Retrieve, Reuse, Revise, Retain*) directly parallels UPI's pattern retrieval, applicability checking, adaptation, and evolution. Unlike classical CBR, UPI separates abstract `PatternDefinition` from individual `PatternOccurrence` cases and enforces statistical validation before retention.
- **Vector Symbolic Architectures (VSA / Hyperdimensional Computing):** VSA uses high-dimensional bundling ($\oplus$), binding ($\otimes$), and permutation ($\rho$) to encode structured role-filler representations that remain inspectable and noise-tolerant. *UPI design takeaway:* Pattern DNA uses multi-typed signatures (structural, temporal, statistical, relational, semantic, context, outcome, modality) so components can be compared *independently* and explained rather than collapsed into an opaque embedding.

## 4. Pattern Mining, Time Series & Process Mining

- **Sequential & Frequent Pattern Mining (SPMF):** Highlights the classic "pattern explosion" problem—frequent mining produces thousands of redundant or spurious rules. *UPI design takeaway:* Separate discovery from `VERIFIED` status; enforce minimum effect size, Benjamini-Hochberg FDR correction, and deduplication.
- **Time-Series Motifs, Discords & Shapelets (STUMPY, TS2Vec):** Matrix profiles find exact/approximate motifs and discords without training; self-supervised representations capture multi-scale dynamics. *UPI design takeaway:* Provide native z-normalized sliding-window motif/discord/change-point discovery in core UPI, plus optional STUMPY/TS2Vec adapters.
- **Process Mining (PM4Py):** Directly-Follows Graphs (DFG) and conformance checking show how event logs reveal state-transition patterns. *UPI design takeaway:* Sequential/event adapter computes transition matrices, frequent subsequences, and conformance ratios.

## 5. Continual Learning, Transfer Learning & Negative Transfer

- **Continual Learning (River, Avalanche):** Catastrophic forgetting occurs when new data overwrites prior knowledge; concept drift (ADWIN / Page-Hinkley) signals distribution shifts. *UPI design takeaway:* Immutable `PatternVersion` history + regression checks + drift monitoring prevent silent overwriting.
- **Negative Transfer Detection (IEEE Survey on Negative Transfer; DEDUCE/AFEC):** Transferring knowledge from an incompatible source domain degrades target performance. *UPI design takeaway:* UPI's Transferability Engine **must** compute domain/structural/context compatibility *and* run controlled target-domain experiments (from-scratch baseline vs. pattern-assisted) before claiming positive transfer, explicitly flagging negative transfer when target metrics worsen.

## 6. Statistical Rigor & False Discovery Prevention

- **Benjamini-Hochberg (BH) FDR Control:** Essential when testing many candidate patterns simultaneously.
- **Bootstrap Confidence Intervals & Permutation Testing:** Non-parametric validation that avoids fragile normality assumptions.
- **Leakage & Bias Guards:** Deduplication of near-identical observations, chronological train/test splits for temporal patterns (preventing temporal leakage), and explicit separation of correlation from causation.
