# System Architecture

## Overview

Lex backend is a FastAPI application providing legal research and document analysis capabilities through a multi-provider LLM system.

---

## High-Level Architecture

```
                              ┌─────────────────┐
                              │   Frontend      │
                              │  (React/Vite)   │
                              └────────┬────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                              FASTAPI BACKEND                                 │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                         API ROUTERS                                   │   │
│  │  /api/cases  │  /api/chat  │  /api/files  │  /api/documents          │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                       │                                      │
│  ┌────────────────────────────────────┼────────────────────────────────┐    │
│  │                         SERVICES LAYER                               │    │
│  │                                                                      │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │    │
│  │  │   Case      │  │  Research   │  │    RAG      │  │  Entity    │ │    │
│  │  │  Manager    │  │ Orchestrator│  │  Retrieval  │  │ Extraction │ │    │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └────────────┘ │    │
│  │                                                                      │    │
│  └────────────────────────────────────┬────────────────────────────────┘    │
│                                       │                                      │
│  ┌────────────────────────────────────┼────────────────────────────────┐    │
│  │                       LLM CLIENT LAYER                               │    │
│  │                                                                      │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                  │    │
│  │  │   Gemini    │  │   Claude    │  │    Grok     │                  │    │
│  │  │  (Primary)  │  │ (Synthesis) │  │ (Real-time) │                  │    │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                  │    │
│  │                                                                      │    │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                       │                                      │
└───────────────────────────────────────┼──────────────────────────────────────┘
                                        │
                                        ▼
                        ┌───────────────────────────────┐
                        │   PostgreSQL + pgvector       │
                        │   (15 tables, vector index)   │
                        └───────────────────────────────┘
```

---

## Component Responsibilities

### API Layer (`app/routers/`)

| Router | Endpoint | Responsibility |
|--------|----------|----------------|
| `cases.py` | `/api/cases` | Case CRUD, file upload, search |
| `chat.py` | `/api/chat` | Chat sessions, message handling |
| `files.py` | `/api/files` | File download, preview |
| `documents.py` | `/api/documents` | Document generation |

### Services Layer (`app/services/`)

| Service | Location | Responsibility |
|---------|----------|----------------|
| `CaseManager` | `case_manager.py` | Case lifecycle, file management |
| `AgenticRAG` | `rag/agentic_rag.py` | Think/search/validate loop for case questions |
| `DocumentRetriever` | `rag/retriever.py` | Basic semantic search |
| `EnterpriseRetriever` | `rag/enterprise_retriever.py` | Advanced hybrid retrieval |
| `DocumentIndexer` | `rag/indexer.py` | Chunking and embedding |
| `EntityExtractor` | `extraction/extractor.py` | Ontology extraction |

### LLM Layer (`app/services/llm/`)

| Client | Primary Use | Special Capabilities |
|--------|-------------|----------------------|
| `GeminiClient` | Search, embedding, vision | Google Search grounding, multimodal |
| `ClaudeClient` | Synthesis, final verdict | Web search tool, 16k synthesis |
| `GrokClient` | Real-time search | xAI live search |

---

## Data Flow: Research Query

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: THINK                                                  │
│  AgenticRAG forms a hypothesis and next subquestion             │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: SEARCH                                                 │
│  EnterpriseRetriever: HyDE → Hybrid Search → RRF → Rerank       │
│  (or targeted in-file search when a document is identified)     │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: VALIDATE                                               │
│  Evidence is checked for sufficiency and confidence             │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: SYNTHESIZE                                             │
│  Final answer is composed from validated evidence               │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
Final Response
```

---

## Data Flow: Document Indexing

```
File Upload
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 1: Text Extraction                                       │
│  - PDF: Gemini Vision structured extraction                     │
│  - DOCX: python-docx text extraction                            │
│  - TXT/MD: Direct read                                          │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 2: Chunking                                              │
│  - Fixed size (1000 chars, 200 overlap)                         │
│  - Paragraph-based                                              │
│  - Semantic (Gemini sections)                                   │
│  - Legal sections (ARTICLE, SECTION, WHEREAS)                   │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 3: Embedding                                             │
│  Gemini embedding-001 → vectors (EMBEDDING_DIMENSIONS)          │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 4: Storage                                               │
│  PostgreSQL + pgvector HNSW index                               │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 5: Entity Extraction (optional)                          │
│  Contracts, parties, clauses, obligations, dates                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Database Schema Overview

```
┌─────────────┐     ┌─────────────┐     ┌─────────────────┐
│   users     │────<│   cases     │────<│   case_files    │
└─────────────┘     └─────────────┘     └────────┬────────┘
                           │                     │
                           │                     ▼
                    ┌──────┴──────┐     ┌─────────────────┐
                    │             │     │ document_chunks │
                    ▼             ▼     └─────────────────┘
            ┌───────────┐  ┌───────────┐
            │ contracts │  │  parties  │
            └─────┬─────┘  └─────┬─────┘
                  │              │
                  └──────┬───────┘
                         ▼
                ┌─────────────────┐
                │ contract_parties│ (linking table)
                └─────────────────┘
```

See [Schema Documentation](./schema/) for complete details.

---

## Key Design Decisions

### 1. Multi-Provider LLM Strategy
- **Why**: No single provider excels at everything
- **Gemini**: Best for search grounding, embeddings, vision
- **Claude**: Best for long-form synthesis, reasoning
- **Grok**: Real-time information

### 2. Enterprise RAG Pipeline
- **Why**: Simple KNN retrieval has ~60% accuracy
- **HyDE**: Embed hypothetical answer, not question (+42% precision)
- **Hybrid**: Semantic + keyword covers more cases (+18-22%)
- **RRF**: Robust fusion of multiple result lists
- **Reranking**: Cross-encoder scoring for final precision

### 3. pgvector with halfvec cast
- **Why**: High-dimensional embeddings need efficient indexing
- **Solution**: Store as vector, index as halfvec (configured via `EMBEDDING_DIMENSIONS`)
- **Benefit**: Full precision storage, efficient HNSW search

### 4. Legal Ontology Extraction
- **Why**: Enable structured queries and analytics
- **Approach**: LLM-based extraction to normalized schema
- **Entities**: Contracts, parties, clauses, obligations, dates

---

## Related Documentation

- [LLM Framework](./llm-framework/) - Provider clients and pipeline
- [RAG System](./rag/) - Retrieval architecture
- [Schema](./schema/) - Database models
- [Case Management](./case-management/) - File operations
