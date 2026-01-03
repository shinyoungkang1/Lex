# Lex Backend Documentation

Technical reference documentation for the Lex legal assistance backend.

## Quick Links

| Section | Description |
|---------|-------------|
| [Architecture](./architecture.md) | System overview and component diagram |
| [Schema](./schema/) | Database models and relationships |
| [Linking](./linking/) | Entity relationship patterns |
| [LLM Framework](./llm-framework/) | AI providers and prompts |
| [RAG](./rag/) | Retrieval-augmented generation |
| [Case Management](./case-management/) | Case and file operations |

---

## System Overview

Lex is a legal research assistant with:

- **LLM integration** (Gemini primary; Claude/Grok optional)
- **Agentic RAG loop** with iterative search and validation
- **Enterprise RAG** with HyDE, hybrid search, RRF fusion, and reranking
- **Legal ontology extraction** (contracts, clauses, obligations, parties)
- **Multimodal support** for images, tables, and charts in documents

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LEX BACKEND                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐             │
│  │   Gemini    │    │   Claude    │    │    Grok     │             │
│  │  (Search,   │    │ (Synthesis, │    │ (Real-time  │             │
│  │  Embed,     │    │  Verdict)   │    │  Search)    │             │
│  │  Vision)    │    │             │    │             │             │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘             │
│         │                  │                  │                     │
│         └──────────────────┼──────────────────┘                     │
│                            ▼                                        │
│              ┌─────────────────────────┐                            │
│              │       AgenticRAG        │                            │
│              │  (Think/Search/Validate)│                            │
│              └────────────┬────────────┘                            │
│                           │                                         │
│         ┌─────────────────┼─────────────────┐                       │
│         ▼                 ▼                 ▼                       │
│  ┌────────────┐   ┌────────────┐   ┌────────────┐                  │
│  │   Cases    │   │    RAG     │   │  Ontology  │                  │
│  │ Management │   │  Retrieval │   │ Extraction │                  │
│  └─────┬──────┘   └─────┬──────┘   └─────┬──────┘                  │
│        │                │                │                          │
│        └────────────────┼────────────────┘                          │
│                         ▼                                           │
│              ┌─────────────────────────┐                            │
│              │   PostgreSQL + pgvector │                            │
│              │   (15 tables, pgvector)  │                            │
│              └─────────────────────────┘                            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Documentation Structure

```
docs/
├── README.md                    # This file
├── architecture.md              # System architecture
│
├── llm-framework/
│   ├── README.md               # LLM overview
│   ├── clients.md              # Provider clients
│   ├── prompts.md              # Extraction prompts
│
├── case-management/
│   ├── README.md               # Case management overview
│   ├── case-manager.md         # CaseManager service
│   ├── file-processing.md      # File upload and indexing
│   └── document-pipeline.md    # Document processing
│
├── schema/
│   ├── README.md               # Database overview
│   ├── core-models.md          # Core tables
│   ├── ontology-models.md      # Legal ontology
│   ├── enums.md                # Enumerated types
│   └── er-diagram.md           # Entity relationships
│
├── rag/
│   ├── README.md               # RAG overview
│   ├── indexer.md              # Document indexing
│   ├── retriever.md            # Basic retrieval
│   ├── enterprise-retriever.md # Enterprise RAG
│   └── multimodal.md           # Image processing
│
└── linking/
    ├── README.md               # Linking overview
    ├── contract-parties.md     # Contract-party links
    ├── clause-references.md    # Citation links
    └── chunk-traceability.md   # Source tracking
```

---

## Key Technologies

| Component | Technology |
|-----------|------------|
| Framework | FastAPI (async) |
| Database | PostgreSQL 18 |
| Vector Search | pgvector (HNSW, dimension via `EMBEDDING_DIMENSIONS`) |
| Full-text Search | PostgreSQL tsvector + GIN |
| ORM | SQLAlchemy 2.0 (async) |
| LLM Providers | Gemini, Claude, Grok |
| Embeddings | Gemini embedding-001 |

---

## Configuration

All configuration is in `app/config.py` with environment variable overrides via `.env`.

Key settings:
- `ENABLE_ENTERPRISE_RAG` - Use advanced retrieval pipeline
- `ENABLE_HYDE` - Hypothetical document embedding
- `ENABLE_RERANKING` - Cross-encoder reranking
- `AGENTIC_RAG_MAX_ITERATIONS` - Agentic loop depth

See [.env.example](../.env.example) for all options.
