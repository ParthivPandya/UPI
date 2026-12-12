# ADR-001: Universal Pattern Envelope & Decoupled Occurrences

- **Status:** Accepted
- **Context:** Storing millions of raw occurrences inside a single pattern record causes bloat and conflates abstract knowledge with instance data.
- **Decision:** Separate `PatternDefinition` from `PatternOccurrence`, `EvidenceBundle`, `EvaluationRecord`, `ApplicabilityProfile`, `DetectorImplementation`, `PatternVersion`, `PatternRelationship`, and `PatternPack`, with 8-dimension typed Pattern DNA.
- **Consequences:** Enables scalable SQLite/PostgreSQL queries, immutable versioning, and multi-dimensional similarity without collapsing patterns into opaque embeddings.
