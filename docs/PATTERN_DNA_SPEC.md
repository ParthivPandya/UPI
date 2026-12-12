# Pattern DNA Specification (v1.0.0)

## Purpose

Pattern DNA (`upi.dna`) encodes a pattern into **8 independently versioned typed signatures** so patterns can be compared across dimensions without collapsing into an opaque vector embedding.

## The 8 Signatures

1. `structural` (v1.0.0): entities, attributes, events, constraints, invariants, symbolic structure.
2. `semantic` (v1.0.0): tags, pattern type, concept tokens, optional embedding vector.
3. `temporal` (v1.0.0): sequences, period, z-normalized shape vector, window metadata.
4. `statistical` (v1.0.0): numerical feature vector, statistical assessment metadata.
5. `relational` (v1.0.0): typed edges (`source->relation->target`) and graph motifs.
6. `context` (v1.0.0): domain, modality, preconditions, applicability conditions, exclusions.
7. `outcome` (v1.0.0): observed/expected outcomes, distribution vector, causal flag.
8. `modality` (v1.0.0): modality, family, multimodal sub-keys.

## Explainable Comparison Output

`PatternDNAEngine.compare()` returns `DNAComparisonResult` containing:
- `dimension_scores`: per-dimension similarity `[0, 1]` (only for dimensions present in both patterns)
- `matching_dimensions` / `mismatching_dimensions`
- `context_differences`
- `confidence_limitations`
- `applicability_note`: explicit warning that DNA similarity does not prove target-domain applicability.
