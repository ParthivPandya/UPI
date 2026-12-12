# ADR-002: Local-First Architecture Without Mandatory LLMs, GPUs, or Vector DBs

- **Status:** Accepted
- **Context:** Requiring external LLM APIs, GPUs, or distributed brokers (Kafka/Neo4j/Pinecone) blocks deterministic scientific validation and local-first adoption.
- **Decision:** Build core UPI on standard CPU scientific Python (`numpy`, `scipy`, `scikit-learn`, `networkx`) and `SQLiteStorageBackend`, keeping PostgreSQL, pgvector, S3, and PyTorch strictly optional adapters.
- **Consequences:** Full reproducibility, zero API cost, fast unit/integration testing, and clean extensibility.
