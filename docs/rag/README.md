# RAG System

Retrieval-Augmented Generation system for legal document search and context retrieval.

---

## Overview

The RAG system provides:
- **Document Indexing** - Semantic chunking with Gemini embeddings
- **Basic Retrieval** - pgvector KNN search with cosine similarity
- **Enterprise Pipeline** - HyDE, hybrid search, RRF fusion, reranking
- **Multimodal Support** - Image, table, and chart extraction and search

---

## Architecture

```
Document Upload
    │
    ▼
┌────────────────────────────────────────────────────────────────┐
│                     DocumentIndexer                            │
│                                                                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐ │
│  │   Chunking   │ →  │   Gemini     │ →  │   PostgreSQL     │ │
│  │  Strategies  │    │  Embedding   │    │   + pgvector     │ │
│  └──────────────┘    └──────────────┘    └──────────────────┘ │
│                                                                │
│  Strategies: fixed_size, paragraph, semantic, legal_section   │
└────────────────────────────────────────────────────────────────┘
    │
    ▼
User Query
    │
    ▼
┌────────────────────────────────────────────────────────────────┐
│                      AgenticRAG                                │
│                                                                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐ │
│  │     PLAN     │ →  │    THINK     │ →  │     SEARCH       │ │
│  │  Hypothesis  │    │   Decide     │    │ Regular/In-File  │ │
│  └──────────────┘    └──────────────┘    └──────────────────┘ │
│                            ▲                     │             │
│                            │                     ▼             │
│                       ┌────┴────┐    ┌──────────────────────┐ │
│                       │ ANSWER? │ ←  │     VALIDATE         │ │
│                       └─────────┘    │   Evidence Check     │ │
│                            │         └──────────────────────┘ │
│                            ▼                                   │
│                     ┌──────────────┐                          │
│                     │  SYNTHESIZE  │                          │
│                     └──────────────┘                          │
└────────────────────────────────────────────────────────────────┘
    │
    │ (uses)
    ▼
┌────────────────────────────────────────────────────────────────┐
│                   EnterpriseRetriever                          │
│                                                                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐ │
│  │    Query     │ →  │    HyDE      │ →  │  Hybrid Search   │ │
│  │ Understanding│    │  Embedding   │    │ Semantic + BM25  │ │
│  └──────────────┘    └──────────────┘    └──────────────────┘ │
│         │                                         │            │
│         ▼                                         ▼            │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐ │
│  │  SearchPlan  │    │  RRF Fusion  │ ←  │    Reranking     │ │
│  └──────────────┘    └──────────────┘    └──────────────────┘ │
│                                                                │
└────────────────────────────────────────────────────────────────┘
    │
    ▼
RetrievalResult → LLM
```

---

## Components

| Component | Location | Purpose |
|-----------|----------|---------|
| AgenticRAG | `app/services/rag/agentic_rag.py` | Hypothesis-driven iterative retrieval |
| DocumentIndexer | `app/services/rag/indexer.py` | Chunk and index documents |
| DocumentRetriever | `app/services/rag/retriever.py` | Basic KNN retrieval |
| EnterpriseRetriever | `app/services/rag/enterprise_retriever.py` | Full retrieval pipeline |
| MultimodalProcessor | `app/services/rag/multimodal.py` | Image/table extraction |

---

## Documentation

| Document | Content |
|----------|---------|
| [Agentic RAG](./agentic-rag.md) | Hypothesis-driven iterative retrieval |
| [Indexer](./indexer.md) | DocumentIndexer, chunking strategies |
| [Retriever](./retriever.md) | Basic DocumentRetriever |
| [Enterprise Retriever](./enterprise-retriever.md) | HyDE, RRF, reranking |
| [Multimodal](./multimodal.md) | Image/table processing |

---

## Quick Reference

### Data Classes

| Class | Location | Purpose |
|-------|----------|---------|
| `AgentState` | agentic_rag.py | Complete agentic RAG state |
| `SearchHypothesis` | agentic_rag.py | Planned search strategy |
| `SearchStep` | agentic_rag.py | Single step in hypothesis |
| `ThinkingStep` | agentic_rag.py | One iteration in thinking loop |
| `ThinkResult` | agentic_rag.py | Structured THINK output |
| `ValidateResult` | agentic_rag.py | Structured VALIDATE output |
| `RetrievedEvidence` | agentic_rag.py | Evidence with source |
| `ChunkInfo` | indexer.py | Chunk with metadata |
| `IndexingResult` | indexer.py | Result from indexing |
| `RetrievedChunk` | retriever.py | Retrieved chunk with score |
| `RetrievalResult` | retriever.py | Search result with context |
| `SearchPlan` | enterprise_retriever.py | Query understanding result |
| `RankedResult` | enterprise_retriever.py | Chunk with fusion scores |
| `ProcessedImage` | multimodal.py | Image with caption/embedding |

### Enums

| Enum | Values |
|------|--------|
| `ChunkingStrategy` | `fixed_size`, `paragraph`, `semantic`, `legal_section` |
| `ContentType` | `text`, `image`, `table`, `chart` |

---

## Configuration

Settings in `app/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `3072` | Vector dimensions |
| `RRF_K` | `60` | RRF constant |
| `SEMANTIC_K` | `20` | Semantic search results |
| `KEYWORD_K` | `20` | Keyword search results |
| `RERANK_CANDIDATES` | `40` | Candidates to rerank |
| `FINAL_TOP_K` | `5` | Final results returned |
| `ENABLE_HYDE` | `true` | Enable HyDE |
| `ENABLE_RERANKING` | `true` | Enable reranking |
| `ENABLE_ENTERPRISE_RAG` | `true` | Use enterprise pipeline |

---

## Database Schema

### document_chunks Table

```sql
-- Note: Dimension configured via EMBEDDING_DIMENSIONS setting (default: 3072)
CREATE TABLE document_chunks (
    id UUID PRIMARY KEY,
    file_id UUID REFERENCES case_files(id),
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding vector(${EMBEDDING_DIMENSIONS}),
    embedding_model TEXT,
    page_number INTEGER,
    section TEXT,
    content_type TEXT DEFAULT 'text',
    image_data BYTEA,
    image_format TEXT,
    caption TEXT,
    description TEXT,
    content_tsv TSVECTOR,
    chunk_metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes
CREATE INDEX ON document_chunks (file_id);
CREATE INDEX ON document_chunks USING GIN (content_tsv);
CREATE INDEX ON document_chunks USING hnsw (
    (embedding::halfvec(${EMBEDDING_DIMENSIONS})) halfvec_cosine_ops
);
```

---

## Usage Example

```python
from app.services.rag.indexer import DocumentIndexer, ChunkingStrategy
from app.services.rag.retriever import DocumentRetriever

# Index a document
indexer = DocumentIndexer()
result = await indexer.index_file(
    file_id=file_id,
    case_id=case_id,
    db=db,
    strategy=ChunkingStrategy.PARAGRAPH,
)
print(f"Indexed {result.chunks_created} chunks")

# Retrieve with basic retriever
retriever = DocumentRetriever(top_k=5)
result = await retriever.retrieve(query, case_id, db)

# Or use enterprise pipeline
result = await retriever.enterprise_search(query, case_id, db)
print(f"Found {result.total_found} chunks")
print(result.context)  # Combined context for LLM
```

---

## Pipeline Stages

1. **Query Understanding** - LLM analyzes query intent and extracts entities
2. **HyDE** - Generate hypothetical answer, embed that instead of query
3. **Hybrid Search** - Parallel semantic (pgvector) + keyword (BM25) search
4. **RRF Fusion** - Combine rankings with Reciprocal Rank Fusion
5. **Reranking** - Gemini cross-encoder scoring
6. **Context Assembly** - Build formatted context with citations

---

## Related

- [LLM Framework](../llm-framework/) - LLM clients and prompts
- [Schema](../schema/) - Database models
- [Architecture](../architecture.md) - System overview
