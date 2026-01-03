# Core Database Models

SQLAlchemy models for users, cases, files, chunks, and chat.

## Location

`app/models/database.py`

---

## Base Classes

### TimestampMixin

Adds `created_at` and `updated_at` timestamps with timezone support.

```python
class TimestampMixin:
    created_at: Mapped[datetime]  # server_default=func.now()
    updated_at: Mapped[datetime]  # onupdate=func.now()
```

### UUIDv7 Generation

All models use UUIDv7 for primary keys (time-ordered, sortable).

```python
from uuid6 import uuid7

def generate_uuid7() -> uuid.UUID:
    return uuid6.uuid7()
```

---

## Users

User accounts for the system.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK, default=uuid7 | User ID |
| `email` | VARCHAR(255) | UNIQUE, NOT NULL | Email address |
| `name` | VARCHAR(255) | NOT NULL | Display name |
| `hashed_password` | VARCHAR(255) | nullable | Password hash |
| `is_active` | BOOLEAN | default=True | Account active |
| `is_verified` | BOOLEAN | default=False | Email verified |
| `created_at` | TIMESTAMPTZ | NOT NULL | Creation time |
| `updated_at` | TIMESTAMPTZ | NOT NULL | Last update |

### Indexes

- `ix_users_email` - Email lookup
- `ix_users_created_at` - Time-based queries

### Relationships

```
User --< Case (owner)
User --< ChatSession
```

---

## Cases

Legal cases/matters containing files and documents.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Case ID |
| `owner_id` | UUID | FK→users, CASCADE | Owner |
| `title` | VARCHAR(500) | NOT NULL | Case title |
| `case_number` | VARCHAR(100) | nullable | Court case number |
| `court` | VARCHAR(255) | nullable | Court name |
| `judge` | VARCHAR(255) | nullable | Assigned judge |
| `client` | VARCHAR(255) | nullable | Client name |
| `matter_type` | VARCHAR(100) | nullable | Type of matter |
| `status` | VARCHAR(50) | default='active' | Case status |
| `parties` | JSON | nullable | Parties as JSON |
| `key_dates` | JSON | nullable | Important dates |
| `tags` | VARCHAR[] | nullable | Tags array |
| `notes` | TEXT | nullable | Case notes |
| `last_indexed_at` | TIMESTAMPTZ | nullable | Last RAG index time |
| `chunk_count` | INTEGER | default=0 | Number of chunks |

### Indexes

- `ix_cases_owner_id` - Owner lookup
- `ix_cases_status` - Status filtering
- `ix_cases_created_at` - Time-based queries
- `ix_cases_title_search` - GIN trigram for fuzzy search

### Relationships

```
Case >-- User (owner)
Case --< CaseFile
Case --< ChatSession
Case --< Contract (ontology)
Case --< Party (ontology)
Case --< ExtractedDate (ontology)
```

---

## CaseFiles

Files uploaded to a case.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | File ID |
| `case_id` | UUID | FK→cases, CASCADE | Parent case |
| `filename` | VARCHAR(500) | NOT NULL | Original filename |
| `filepath` | VARCHAR(1000) | NOT NULL | Storage path |
| `category` | VARCHAR(50) | default='uploads' | File category |
| `subcategory` | VARCHAR(100) | nullable | Subcategory |
| `file_type` | VARCHAR(50) | - | Extension (pdf, docx) |
| `file_size` | INTEGER | - | Size in bytes |
| `mime_type` | VARCHAR(100) | nullable | MIME type |
| `source_url` | TEXT | nullable | For web-sourced files |
| `access_date` | TIMESTAMPTZ | nullable | When URL was accessed |
| `verification_status` | VARCHAR(50) | nullable | verified/unverified/failed |
| `verification_source` | TEXT | nullable | How verified |
| `citation` | TEXT | nullable | Citation format |
| `is_indexed` | BOOLEAN | default=False | RAG indexed? |
| `indexed_at` | TIMESTAMPTZ | nullable | When indexed |
| `chunk_count` | INTEGER | default=0 | Number of chunks |

### Categories

| Category | Description |
|----------|-------------|
| `uploads` | User-uploaded documents |
| `research` | Web-sourced research materials |
| `generated` | AI-generated documents |

### Indexes

- `ix_case_files_case_id` - Case lookup
- `ix_case_files_category` - Category filtering
- `ix_case_files_is_indexed` - Index status

### Relationships

```
CaseFile >-- Case
CaseFile --< DocumentChunk
CaseFile --o Contract (optional source)
```

---

## DocumentChunks

Chunked document content for RAG retrieval.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Chunk ID |
| `file_id` | UUID | FK→case_files, CASCADE | Source file |
| `chunk_index` | INTEGER | NOT NULL | Position in file |
| `content` | TEXT | NOT NULL | Text content |
| `page_number` | INTEGER | nullable | Page number |
| `content_type` | VARCHAR(20) | default='text' | text/image/table/chart |
| `image_data` | BYTEA | nullable | Binary image data |
| `image_format` | VARCHAR(10) | nullable | png/jpg/etc |
| `image_width` | INTEGER | nullable | Width in pixels |
| `image_height` | INTEGER | nullable | Height in pixels |
| `caption` | TEXT | nullable | Image caption |
| `description` | TEXT | nullable | Detailed description |
| `surrounding_text` | TEXT | nullable | Context text |
| `embedding` | VECTOR(`EMBEDDING_DIMENSIONS`) | nullable | Embedding vector |
| `embedding_model` | VARCHAR(50) | nullable | Model used |
| `section` | VARCHAR(255) | nullable | Document section |
| `chunk_metadata` | JSON | nullable | Additional metadata |

### Content Types

| Type | Description |
|------|-------------|
| `text` | Plain text content |
| `image` | Extracted image |
| `table` | Table structure |
| `chart` | Chart/graph |

### Vector Indexing

```sql
-- HNSW index with halfvec cast (dimension via EMBEDDING_DIMENSIONS)
CREATE INDEX idx_document_chunks_embedding ON document_chunks
USING hnsw ((embedding::halfvec(${EMBEDDING_DIMENSIONS})) halfvec_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- GIN index for full-text search
CREATE INDEX idx_document_chunks_tsv ON document_chunks
USING gin(content_tsv);
```

### Indexes

- `ix_document_chunks_file_id` - File lookup
- `ix_document_chunks_chunk_index` - Ordering
- `ix_document_chunks_content_type` - Type filtering
- HNSW vector index (halfvec cast)
- GIN tsvector index

### Relationships

```
DocumentChunk >-- CaseFile
DocumentChunk --o Clause (source)
DocumentChunk --o ExtractedDate (source)
```

---

## ChatSessions

Conversation sessions with the assistant.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Session ID |
| `user_id` | UUID | FK→users, CASCADE | Owner |
| `case_id` | UUID | FK→cases, SET NULL | Associated case |
| `title` | VARCHAR(500) | nullable | Session title |
| `is_active` | BOOLEAN | default=True | Session active |
| `pending_clarification` | JSON | nullable | Clarification state |

### Indexes

- `ix_chat_sessions_user_id` - User lookup
- `ix_chat_sessions_case_id` - Case lookup
- `ix_chat_sessions_created_at` - Time ordering

### Relationships

```
ChatSession >-- User
ChatSession >-o Case (optional)
ChatSession --< ChatMessage
```

---

## ChatMessages

Individual messages in a chat session.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Message ID |
| `session_id` | UUID | FK→chat_sessions, CASCADE | Session |
| `role` | VARCHAR(20) | NOT NULL | user/assistant |
| `content` | TEXT | NOT NULL | Message text |
| `message_type` | VARCHAR(50) | default='response' | Message type |
| `confidence` | FLOAT | nullable | Response confidence |
| `web_search_used` | BOOLEAN | default=False | Used web search |
| `sources` | VARCHAR[] | nullable | Source URLs |
| `references` | JSON | nullable | File references |
| `pipeline_metadata` | JSON | nullable | Debug info |
| `created_at` | TIMESTAMPTZ | NOT NULL | Creation time |

### Message Types

| Type | Description |
|------|-------------|
| `response` | Normal response |
| `clarification` | Clarification request |
| `error` | Error message |

### Reference Format

```json
{
  "file_references": [
    {
      "file_id": "uuid",
      "file_name": "contract.pdf",
      "chunk_ids": ["uuid1", "uuid2"],
      "relevance": 0.92
    }
  ]
}
```

### Indexes

- `ix_chat_messages_session_id` - Session lookup
- `ix_chat_messages_created_at` - Time ordering
- `ix_chat_messages_session_created` - Composite index

### Relationships

```
ChatMessage >-- ChatSession
```

---

## GeneratedDocuments

AI-generated documents (memos, briefs, etc).

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Document ID |
| `case_id` | UUID | FK→cases, CASCADE | Parent case |
| `session_id` | UUID | FK→chat_sessions, SET NULL | Source session |
| `title` | VARCHAR(500) | NOT NULL | Document title |
| `document_type` | VARCHAR(50) | NOT NULL | memo/brief/motion |
| `file_format` | VARCHAR(10) | NOT NULL | docx/pdf/pptx |
| `filepath` | VARCHAR(1000) | NOT NULL | Storage path |
| `version` | INTEGER | default=1 | Version number |
| `parent_id` | UUID | FK→self, SET NULL | Previous version |
| `word_count` | INTEGER | nullable | Word count |
| `sources_used` | VARCHAR[] | nullable | Source files |

### Document Types

| Type | Description |
|------|-------------|
| `memo` | Legal memorandum |
| `brief` | Legal brief |
| `motion` | Court motion |
| `letter` | Legal letter |
| `contract` | Contract draft |

### Indexes

- `ix_generated_documents_case_id` - Case lookup
- `ix_generated_documents_type` - Type filtering

### Relationships

```
GeneratedDocument >-- Case
GeneratedDocument >-o ChatSession
GeneratedDocument >-o GeneratedDocument (parent version)
```

---

## Related

- [Ontology Models](./ontology-models.md) - Legal entity models
- [Enums](./enums.md) - Enumerated types
- [ER Diagram](./er-diagram.md) - Visual relationships
