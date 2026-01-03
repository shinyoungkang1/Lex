# File Processing

Upload, indexing, and chunking workflow for case documents.

---

## Overview

When a file is uploaded to a case:
1. **Save to disk** in case directory structure
2. **Create database record** (CaseFile)
3. **Auto-process** (optional) - index and extract entities

---

## Upload Flow

```
HTTP Upload Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                    API Endpoint                         │
│            POST /cases/{case_id}/files/upload           │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  Verify Case Exists                     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│               Determine File Path                       │
│                                                         │
│   case_files/{case_id}/{category}/{subcategory}/file    │
│                                                         │
│   Handle duplicates: file.pdf → file_1.pdf → file_2.pdf │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                   Save File to Disk                     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│               Create CaseFile Record                    │
│                                                         │
│   - filename, filepath, file_type                       │
│   - category, subcategory                               │
│   - file_size, mime_type                                │
│   - is_indexed = False                                  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│         Background Processing (if auto_process)         │
│                                                         │
│   Supported types: pdf, docx, doc, txt, md              │
│                                                         │
│   ┌───────────────────────────────────────────────────┐ │
│   │              DocumentProcessor                     │ │
│   │                                                   │ │
│   │   1. Text Indexing → document_chunks              │ │
│   │   2. Image Extraction → image chunks              │ │
│   │   3. Entity Extraction → ontology tables          │ │
│   │   4. Graph Sync → Apache AGE                      │ │
│   └───────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## API Upload Endpoint

### POST `/cases/{case_id}/files/upload`

```python
@router.post("/{case_id}/files/upload", response_model=SuccessResponse)
async def upload_file(
    case_id: UUID,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category: str = Form("uploads"),
    subcategory: Optional[str] = Form(None),
    auto_process: bool = Form(True),
    db: AsyncSession = Depends(get_db),
):
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `case_id` | UUID | required | Case to upload to |
| `file` | UploadFile | required | File to upload |
| `category` | str | `"uploads"` | File category |
| `subcategory` | str | `None` | Optional subcategory |
| `auto_process` | bool | `True` | Auto-index and extract |

**Response:**

```json
{
  "message": "File uploaded successfully (processing started)",
  "id": "550e8400-e29b-41d4-a716-446655440000"
}
```

---

## File Categories

| Category | Use Case |
|----------|----------|
| `uploads` | Default for user uploads |
| `pleadings` | Court filings |
| `discovery` | Discovery materials |
| `evidence` | Evidence documents |
| `correspondence` | Emails and letters |
| `research` | Legal research |
| `generated` | AI-generated documents |

---

## Indexing Process

When auto_process is enabled:

### 1. Text Extraction

```python
# Based on file type
if file_type == "pdf":
    text = await self._extract_pdf_text(file_path)
elif file_type in ["docx", "doc"]:
    text = await self._extract_docx_text(file_path)
elif file_type in ["txt", "md"]:
    text = file_path.read_text()
```

### 2. Chunking

Default strategy: `ChunkingStrategy.SEMANTIC`

```python
# Uses Gemini for structured extraction
chunks = await indexer.index_document(
    file_id=file_id,
    content=text,
    db=db,
    strategy=ChunkingStrategy.SEMANTIC,
)
```

### 3. Embedding

```python
# Batch embedding with Gemini
batch_size = 20
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    texts = [c.content for c in batch]
    embeddings = await gemini.embed_batch(texts)
```

### 4. Storage

Chunks stored with:
- `content` - Chunk text
- `embedding` - vector (via `EMBEDDING_DIMENSIONS`)
- `page_number` - Source page
- `section` - Section heading
- `chunk_metadata` - Start/end chars, doc_title

---

## Background Processing

Processing happens via FastAPI BackgroundTasks:

```python
if auto_process and file_type in ["pdf", "docx", "doc", "txt", "md"]:
    background_tasks.add_task(
        process_file_background,
        file_id=file_id,
        db_session_factory=get_db_session_factory(),
    )
```

**Benefits:**
- Non-blocking file upload
- User gets immediate response
- Processing runs asynchronously

---

## Processing Status

### Get Status

```http
GET /cases/{case_id}/files/{file_id}/status
```

**Response:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "contract.pdf",
  "status": "indexing",
  "is_indexed": false,
  "indexed_at": null,
  "chunk_count": 0
}
```

**Status Values:**

| Status | Description |
|--------|-------------|
| `pending` | Not yet started |
| `indexing` | Creating text chunks |
| `extracting_images` | Processing images |
| `extracting_entities` | Extracting ontology entities |
| `syncing_graph` | Syncing to knowledge graph |
| `completed` | Successfully finished |
| `failed` | Processing failed |

---

## Manual Processing

### Process Single File

```http
POST /cases/{case_id}/files/{file_id}/process?reprocess=true
```

### Reindex All Files

```http
POST /cases/{case_id}/index?reprocess=false
```

Only processes files where `is_indexed = false` unless `reprocess=true`.

---

## Duplicate Handling

When uploading a file with an existing name:

```python
# Handle duplicate filenames
counter = 1
original_stem = dest_path.stem
while dest_path.exists():
    dest_path = dest_dir / f"{original_stem}_{counter}{dest_path.suffix}"
    counter += 1
```

Example:
- `contract.pdf` → uploaded
- `contract.pdf` → saved as `contract_1.pdf`
- `contract.pdf` → saved as `contract_2.pdf`

---

## Supported File Types

| Type | Extension | Auto-Process |
|------|-----------|--------------|
| PDF | `.pdf` | Yes |
| Word | `.docx`, `.doc` | Yes |
| Text | `.txt` | Yes |
| Markdown | `.md` | Yes |
| Images | `.png`, `.jpg`, `.jpeg` | No (stored only) |
| Excel | `.xlsx`, `.xls` | No |
| PowerPoint | `.pptx`, `.ppt` | No |

---

## Error Handling

Upload errors return FileUploadResult with error:

```python
if not case:
    return FileUploadResult(
        file_id=UUID(int=0),
        filename=filename,
        size=len(content),
        success=False,
        error="Case not found",
    )
```

Processing errors are logged but don't fail the upload:

```python
try:
    chunks_created = await self._index_document(...)
except Exception as e:
    logger.error(f"Indexing error: {e}")
    result.errors.append(f"Indexing failed: {str(e)}")
    # Continue with other processing steps
```

---

## Related

- [Case Manager](./case-manager.md) - File CRUD operations
- [Document Pipeline](./document-pipeline.md) - Full pipeline details
- [RAG Indexer](../rag/indexer.md) - Chunking and embedding
- [Multimodal](../rag/multimodal.md) - Image extraction
