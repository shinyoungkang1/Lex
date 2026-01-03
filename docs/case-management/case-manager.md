# Case Manager

Service layer for case and file management operations.

## Location

`app/services/case_manager.py`

---

## Overview

The CaseManager provides:
- **Case CRUD** - Create, read, update, delete cases
- **File Operations** - Upload, download, delete files
- **Statistics** - Case metrics and analytics
- **Indexing** - Trigger document indexing

---

## Data Classes

### CaseStats

```python
@dataclass
class CaseStats:
    total_files: int
    indexed_files: int
    total_chunks: int
    total_size_bytes: int
    chat_sessions: int
    created_at: datetime
    last_updated: datetime
```

### FileUploadResult

```python
@dataclass
class FileUploadResult:
    file_id: UUID
    filename: str
    size: int
    success: bool
    indexed: bool = False
    error: Optional[str] = None
```

---

## CaseManager Class

### Constructor

```python
def __init__(
    self,
    indexer: Optional[DocumentIndexer] = None,
):
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `indexer` | `None` | Document indexer (auto-created if None) |

---

## Case Methods

### create_case

```python
async def create_case(
    self,
    db: AsyncSession,
    title: str,
    owner_id: Optional[UUID] = None,
    case_number: Optional[str] = None,
    court: Optional[str] = None,
    judge: Optional[str] = None,
    client: Optional[str] = None,
    matter_type: Optional[str] = None,
) -> Case:
```

**Creates:**
- Case record in database
- Case directory on disk with subdirectories:
  - `pleadings/`
  - `discovery/`
  - `evidence/`
  - `correspondence/`
  - `research/`
  - `generated/`

### get_case

```python
async def get_case(
    self,
    db: AsyncSession,
    case_id: UUID,
) -> Optional[Case]:
```

Returns case by ID or None.

### list_cases

```python
async def list_cases(
    self,
    db: AsyncSession,
    owner_id: Optional[UUID] = None,
    status: Optional[str] = None,
) -> List[Case]:
```

Lists cases with optional filtering by owner or status.

### delete_case

```python
async def delete_case(
    self,
    db: AsyncSession,
    case_id: UUID,
) -> bool:
```

**Deletes:**
- Case directory from disk
- Case record (cascades to files, chunks, sessions)

### get_case_stats

```python
async def get_case_stats(
    self,
    db: AsyncSession,
    case_id: UUID,
) -> Optional[CaseStats]:
```

Returns statistics including:
- Total and indexed file counts
- Total chunk count
- Total size in bytes
- Chat session count
- Creation and update timestamps

---

## File Methods

### upload_file

```python
async def upload_file(
    self,
    db: AsyncSession,
    case_id: UUID,
    filename: str,
    content: bytes,
    category: str = "uploads",
    subcategory: Optional[str] = None,
    mime_type: Optional[str] = None,
    auto_index: bool = True,
) -> FileUploadResult:
```

**Process:**
1. Verify case exists
2. Determine destination path
3. Handle duplicate filenames (append `_1`, `_2`, etc.)
4. Write file to disk
5. Create CaseFile record
6. Auto-index if enabled and supported file type

**Supported Auto-Index Types:**
- `pdf`
- `docx`, `doc`
- `txt`, `md`

### delete_file

```python
async def delete_file(
    self,
    db: AsyncSession,
    case_id: UUID,
    file_id: UUID,
) -> bool:
```

Deletes:
- Physical file from disk
- CaseFile record (cascades to chunks)

### list_files

```python
async def list_files(
    self,
    db: AsyncSession,
    case_id: UUID,
    category: Optional[str] = None,
) -> List[CaseFile]:
```

Lists files with optional category filter.

### get_file_content

```python
async def get_file_content(
    self,
    db: AsyncSession,
    case_id: UUID,
    file_id: UUID,
) -> Optional[tuple[bytes, str, str]]:
```

Returns tuple of (content, filename, mime_type) or None.

---

## Indexing Methods

### reindex_case

```python
async def reindex_case(
    self,
    db: AsyncSession,
    case_id: UUID,
) -> List[IndexingResult]:
```

Reindexes all files in a case, returning results for each file.

---

## Usage Examples

### Create a Case

```python
from app.services.case_manager import CaseManager

manager = CaseManager()

case = await manager.create_case(
    db=db,
    title="Smith vs. Jones",
    case_number="2024-CV-1234",
    court="Superior Court of California",
    judge="Hon. Jane Doe",
    client="John Smith",
    matter_type="litigation",
)

print(f"Created case: {case.id}")
```

### Upload a File

```python
with open("contract.pdf", "rb") as f:
    content = f.read()

result = await manager.upload_file(
    db=db,
    case_id=case.id,
    filename="contract.pdf",
    content=content,
    category="evidence",
    auto_index=True,
)

if result.success:
    print(f"Uploaded: {result.filename} ({result.file_id})")
    print(f"Indexed: {result.indexed}")
else:
    print(f"Failed: {result.error}")
```

### Get Case Statistics

```python
stats = await manager.get_case_stats(db, case_id)

if stats:
    print(f"Files: {stats.total_files} ({stats.indexed_files} indexed)")
    print(f"Chunks: {stats.total_chunks}")
    print(f"Size: {stats.total_size_bytes / 1024 / 1024:.2f} MB")
    print(f"Chat sessions: {stats.chat_sessions}")
```

### List Files

```python
# All files
files = await manager.list_files(db, case_id)

# Files in evidence category
evidence_files = await manager.list_files(db, case_id, category="evidence")

for f in files:
    status = "✓" if f.is_indexed else "○"
    print(f"{status} {f.filename} ({f.file_type})")
```

### Delete a Case

```python
deleted = await manager.delete_case(db, case_id)
if deleted:
    print("Case and all files deleted")
```

---

## File Organization

Files are organized by category:

| Category | Purpose |
|----------|---------|
| `pleadings` | Court filings (complaints, motions, briefs) |
| `discovery` | Discovery materials (interrogatories, depositions) |
| `evidence` | Evidence documents (exhibits, photos) |
| `correspondence` | Emails and letters |
| `research` | Legal research and memos |
| `generated` | AI-generated documents |
| `uploads` | Default category for uploads |

---

## Error Handling

The CaseManager handles errors gracefully:

```python
# File upload errors
result = await manager.upload_file(...)
if not result.success:
    print(f"Upload failed: {result.error}")
    # Error could be: "Case not found", disk error, etc.

# Missing case
case = await manager.get_case(db, nonexistent_id)
if case is None:
    print("Case not found")

# Delete operations return False if not found
deleted = await manager.delete_case(db, nonexistent_id)
if not deleted:
    print("Case not found or already deleted")
```

---

## Related

- [File Processing](./file-processing.md) - Upload flow details
- [Document Pipeline](./document-pipeline.md) - Processing stages
- [RAG Indexer](../rag/indexer.md) - Document indexing
- [Schema](../schema/core-models.md) - Case and CaseFile models
