# Case Management

Legal case management system for files, indexing, and processing.

---

## Overview

The case management system provides:
- **Case CRUD** - Create, read, update, delete cases
- **File Management** - Upload, organize, and delete files
- **Auto-Processing** - Background indexing and entity extraction
- **Search** - RAG-powered document search within cases

---

## Architecture

```
                        API Request
                             │
                             ▼
                     ┌───────────────┐
                     │  CaseRouter   │
                     │ (FastAPI API) │
                     └───────┬───────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
      ┌─────────────┐ ┌───────────┐ ┌───────────────┐
      │ CaseManager │ │ Retriever │ │ DocumentProc. │
      │  (Service)  │ │  (Search) │ │  (Pipeline)   │
      └──────┬──────┘ └─────┬─────┘ └───────┬───────┘
             │              │               │
             └──────────────┼───────────────┘
                            ▼
                    ┌───────────────┐
                    │   Database    │
                    │ PostgreSQL    │
                    └───────────────┘
```

---

## Components

| Component | Location | Purpose |
|-----------|----------|---------|
| CaseManager | `app/services/case_manager.py` | Case and file CRUD operations |
| DocumentProcessor | `app/services/processing/pipeline.py` | Document processing pipeline |
| CaseRouter | `app/routers/cases.py` | REST API endpoints |

---

## Documentation

| Document | Content |
|----------|---------|
| [Case Manager](./case-manager.md) | CaseManager service methods |
| [File Processing](./file-processing.md) | Upload, indexing, and chunking |
| [Document Pipeline](./document-pipeline.md) | Full processing pipeline stages |

---

## Quick Reference

### Data Classes

| Class | Location | Purpose |
|-------|----------|---------|
| `CaseStats` | case_manager.py | Statistics for a case |
| `FileUploadResult` | case_manager.py | Result of file upload |
| `ProcessingResult` | pipeline.py | Result of document processing |

### Enums

| Enum | Values |
|------|--------|
| `ProcessingStatus` | `pending`, `indexing`, `extracting_images`, `extracting_entities`, `syncing_graph`, `completed`, `failed` |

---

## API Endpoints

### Case CRUD

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/cases` | Create new case |
| `GET` | `/cases` | List all cases |
| `GET` | `/cases/{case_id}` | Get case details |
| `PUT` | `/cases/{case_id}` | Update case |
| `DELETE` | `/cases/{case_id}` | Delete case |

### File Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/cases/{case_id}/files` | Get file tree |
| `POST` | `/cases/{case_id}/files/upload` | Upload file |
| `DELETE` | `/cases/{case_id}/files/{file_id}` | Delete file |

### Search & Processing

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/cases/{case_id}/search?q=...` | RAG search |
| `POST` | `/cases/{case_id}/files/{file_id}/process` | Process file |
| `GET` | `/cases/{case_id}/files/{file_id}/status` | Get processing status |
| `POST` | `/cases/{case_id}/index` | Reindex all files |
| `GET` | `/cases/{case_id}/chunks/{chunk_id}/image` | Get chunk image |

---

## Directory Structure

When a case is created, directories are set up:

```
case_files/
└── {case_id}/
    ├── pleadings/
    ├── discovery/
    ├── evidence/
    ├── correspondence/
    ├── research/
    └── generated/
```

---

## Processing Flow

```
File Upload
    │
    ├─→ Save to disk
    ├─→ Create CaseFile record
    │
    └─→ Background Processing (if auto_process=true)
         │
         ├─→ 1. Text Indexing (DocumentIndexer)
         │      → document_chunks with embeddings
         │
         ├─→ 2. Image Extraction (MultimodalProcessor)
         │      → image chunks with captions
         │
         ├─→ 3. Entity Extraction (EntityExtractor)
         │      → contracts, parties, clauses, obligations
         │
         └─→ 4. Graph Sync (GraphSync)
                → Apache AGE nodes/edges
```

---

## Configuration

Settings in `app/config.py`:

| Setting | Description |
|---------|-------------|
| `CASE_FILES_DIR` | Base directory for case files |
| `ENABLE_ENTERPRISE_RAG` | Use enterprise retrieval pipeline |
| `ENABLE_HYDE` | Enable HyDE for retrieval |
| `ENABLE_RERANKING` | Enable reranking |

---

## Related

- [RAG System](../rag/) - Document retrieval
- [LLM Framework](../llm-framework/) - LLM integration
- [Schema](../schema/) - Database models
- [Linking](../linking/) - Entity relationships
