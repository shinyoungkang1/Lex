# Database Schema

PostgreSQL database with pgvector extension for semantic search.

## Overview

| Category | Tables | Purpose |
|----------|--------|---------|
| Core | 7 | Users, cases, files, chunks, chat |
| Ontology | 6 | Contracts, parties, clauses, obligations |
| Linking | 2 | Association tables |

**Total**: 15 tables, 7 enums, 40+ indexes

---

## Quick Reference

### Core Tables
- [users](./core-models.md#users) - User accounts
- [cases](./core-models.md#cases) - Legal cases/matters
- [case_files](./core-models.md#case_files) - Uploaded documents
- [document_chunks](./core-models.md#document_chunks) - RAG chunks with embeddings
- [chat_sessions](./core-models.md#chat_sessions) - Conversation sessions
- [chat_messages](./core-models.md#chat_messages) - Individual messages
- [generated_documents](./core-models.md#generated_documents) - AI-generated docs

### Ontology Tables
- [contracts](./ontology-models.md#contracts) - Extracted contract data
- [parties](./ontology-models.md#parties) - Parties (canonical entities)
- [clauses](./ontology-models.md#clauses) - Contract clauses (CUAD taxonomy)
- [obligations](./ontology-models.md#obligations) - Obligations/duties
- [legal_references](./ontology-models.md#legal_references) - Case law, statutes
- [extracted_dates](./ontology-models.md#extracted_dates) - Deadlines, key dates

### Linking Tables
- [contract_parties](./ontology-models.md#contract_parties) - Contract ↔ Party (many-to-many)
- [clause_legal_references](./ontology-models.md#clause_legal_references) - Clause ↔ Citation (many-to-many)

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Database | PostgreSQL 18 | Primary storage |
| Vector Extension | pgvector | Similarity search |
| Vector Index | HNSW | Fast approximate KNN |
| Full-text Index | GIN on tsvector | BM25-style search |
| ORM | SQLAlchemy 2.0 | Async database access |
| ID Generation | UUIDv7 | Time-ordered, sortable IDs |

---

## Key Design Patterns

### 1. UUIDv7 for All Primary Keys
```python
id: Mapped[uuid.UUID] = mapped_column(
    UUID(as_uuid=True),
    primary_key=True,
    default=uuid7
)
```
- Time-ordered for efficient indexing
- Globally unique
- Embeds timestamp

### 2. Vector Storage with halfvec Cast
```sql
-- Store full precision (dimension via EMBEDDING_DIMENSIONS setting)
embedding vector(${EMBEDDING_DIMENSIONS})

-- Index with halfvec for efficiency
CREATE INDEX idx_embedding ON document_chunks
USING hnsw ((embedding::halfvec(${EMBEDDING_DIMENSIONS})) halfvec_cosine_ops);
```

### 3. Auto-generated tsvector
```sql
content_tsv tsvector GENERATED ALWAYS AS
    (to_tsvector('english', content)) STORED
```
- Computed column for full-text search
- GIN index for fast keyword matching

### 4. JSON for Flexible Attributes
```python
custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)
risk_assessment: Mapped[Optional[dict]] = mapped_column(JSON)
```
- Extensible without schema changes
- LLM-generated structured data

### 5. Cascade Delete Strategy
```python
# Hard cascade - delete children with parent
files: Mapped[List["CaseFile"]] = relationship(
    cascade="all, delete-orphan"
)

# Soft cascade - set null on delete
chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
    ForeignKey("document_chunks.id", ondelete="SET NULL")
)
```

---

## Documentation

- [Core Models](./core-models.md) - Users, cases, files, chunks, chat
- [Ontology Models](./ontology-models.md) - Contracts, parties, clauses
- [Enums](./enums.md) - All enumerated types
- [ER Diagram](./er-diagram.md) - Visual relationships

---

## Source Files

| File | Content |
|------|---------|
| `app/models/database.py` | Core models |
| `app/models/ontology.py` | Legal ontology models |
| `init.sql` | DDL schema |
