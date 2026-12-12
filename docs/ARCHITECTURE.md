# UPI Architecture Overview

```mermaid
flowchart LR
    Raw["Raw Data (CSV, TS, Audio, Video, Graphs, Code, Multimodal)"] --> Ing["Engine 1: Universal Ingestion"]
    Ing --> Disc["Engine 2: Pluggable Discovery + Novelty"]
    Disc --> Env["Universal Pattern Envelope + 8D DNA"]
    Env --> Val["Validation (Permutations, Binomial, BH FDR, Leakage Guards)"]
    Val --> Reg[("Replaceable Registry: SQLite / Postgres+pgvector / DuckDB / S3")]
    Reg --> Match["Hybrid Matching & Executable Scanner"]
    Reg --> Contra["Contradiction Engine"]
    Reg --> Comp["Composition Grammar"]
    Reg --> Trans["Transferability & Negative-Transfer"]
    Reg --> Evo["Evolution & Drift Monitor"]
    Reg --> Packs["Signed JSON Pattern Packs (HMAC / Ed25519)"]
    Reg --> API["Python Sync/Async SDK / FastAPI / Typer CLI / MCP"]
```

## End-to-End Discovery, Validation & Transfer Sequence

```mermaid
sequenceDiagram
    participant User
    participant SDK as PatternEngine
    participant Ing as IngestionEngine
    participant Disc as DiscoveryEngine
    participant Val as ValidationEngine
    participant Reg as StorageBackend
    participant Trans as TransferabilityEngine

    User->>SDK: ingest(source, modality, domain)
    SDK->>Ing: normalize + quality + SHA-256 hash
    Ing-->>SDK: DatasetBundle
    User->>SDK: discover(dataset)
    SDK->>Disc: run plugins + NoveltyDetector
    Disc-->>SDK: Candidates (PROVISIONAL / UNVERIFIED)
    User->>SDK: register(candidate)
    SDK->>Reg: save PatternDefinition + PatternVersion
    User->>SDK: evaluate(candidate, dataset=independent_ds)
    SDK->>Val: permutation/bootstrap/leakage checks
    Val-->>SDK: EvaluationRecord (VERIFIED if independent & gates pass)
    User->>SDK: evaluate_transfer(pattern_id, X_target, y_target)
    SDK->>Trans: k-fold baseline vs pattern-assisted
    Trans-->>User: TransferExperimentReport (positive / neutral / negative_transfer)
```

## Design Invariants

1. **Decoupled Entities:** `PatternDefinition` is stored independently from `PatternOccurrence`, `EvidenceBundle`, `EvaluationRecord`, `PatternVersion`, `ApplicabilityProfile`, `DetectorImplementation`, `PatternRelationship`, and `PatternPack`.
2. **Replaceable Storage:** All persistence goes through `upi.storage.base.StorageBackend`.
3. **No Mandatory External AI Services:** Every engine operates deterministically without LLMs, GPUs, or vector databases.
4. **Scientific Guardrails:** Discovery never implies verification; correlation never implies causation; similarity never implies transferability.
