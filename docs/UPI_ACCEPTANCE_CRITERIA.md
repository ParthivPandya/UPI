# UPI Acceptance Criteria (Definition of Done)

UPI is complete only when all criteria below are verified by automated tests and reproducible execution:

1. **Universal Pattern Envelope & Separation of Entities:**
   - `PatternDefinition`, `PatternOccurrence`, `EvidenceBundle`, `ApplicabilityProfile`, `DetectorImplementation`, `EvaluationRecord`, `PatternVersion`, `PatternRelationship`, and `PatternPack` exist as typed Pydantic v2 models with exported JSON Schema and JSON-LD / PROV-O serialization.
2. **Pattern DNA:**
   - Generates 8 independently versioned signatures and computes explainable multi-dimensional similarity (reporting matching dimensions, mismatching dimensions, context differences, and confidence limitations).
3. **Ingestion & Discovery:**
   - Ingests tabular, time-series, sequential/event, graph, text, and software AST data with provenance hashing and quality checks.
   - Discovers patterns automatically via pluggable algorithms (statistical, temporal, sequential, structural, semantic, software AST, novelty) without manual pattern definition.
4. **Validation & Anti-False-Discovery:**
   - Records positive, negative, boundary, and contradictory evidence.
   - Performs bootstrap CIs, permutation tests, effect sizes, and Benjamini-Hochberg FDR correction.
   - Blocks `VERIFIED` promotion on high-frequency noise, duplicates, or leaked splits.
5. **Contradiction, Composition & Evolution:**
   - Classifies contradictions (true contradiction vs. context/population/temporal split vs. incomplete evidence) while preserving both patterns.
   - Composes patterns via Pattern Grammar (`->`, `&`, `|`, `when`) and checks evidence support.
   - Supports immutable versioning, split, merge, generalize, specialize, retire, and revive.
6. **Transferability & Negative-Transfer Detection:**
   - Evaluates domain/structural/context compatibility and measures target-domain performance against a from-scratch baseline, explicitly detecting negative transfer.
7. **Interfaces & Ecosystem:**
   - Working Python SDK (`PatternEngine`), FastAPI REST API with OpenAPI, and Typer CLI (`search`, `install`, `inspect`, `validate`, `compare`, `export`, `benchmark`, `discover`).
8. **End-to-End 3-Domain Verification:**
   - Reproducible end-to-end workflow and benchmarks across 3+ unrelated domains (industrial time series, software/event sequences, structured/semantic domain), with all tests passing.
