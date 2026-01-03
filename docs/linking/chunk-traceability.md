# Chunk Traceability

Tracing extracted entities back to source document chunks.

## Location

- `app/models/ontology.py` - `Clause.chunk_id`, `ExtractedDate.chunk_id`
- `app/models/database.py` - `DocumentChunk`

---

## Purpose

Chunk traceability enables:
- **Source verification** - See original text for any extracted entity
- **Context retrieval** - Get surrounding content for better understanding
- **Audit trail** - Track where extracted data came from
- **Correction workflow** - Navigate back to source to fix errors

---

## Linking Pattern

Entities link to chunks via optional foreign keys with SET NULL on delete:

```
DocumentChunk
    ↑
    │  chunk_id (SET NULL on delete)
    │
    ├── Clause
    └── ExtractedDate
```

### Why SET NULL?

If a chunk is deleted (e.g., file re-indexed), the extracted entity remains but loses its source link. This is preferable to cascading deletion of all extracted data.

---

## Schema

### Clause.chunk_id

```python
class Clause(Base):
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="SET NULL"),
    )
```

Indexed: `ix_clauses_chunk_id`

### ExtractedDate.chunk_id

```python
class ExtractedDate(Base):
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="SET NULL"),
    )
```

---

## Usage Patterns

### During Extraction

When extracting entities, store the source chunk ID:

```python
# After identifying clause in document
clause = Clause(
    contract_id=contract.id,
    category=ClauseCategory.INDEMNIFICATION,
    text=extracted_text,
    page_number=chunk.page_number,
    chunk_id=chunk.id,  # Link to source
)
db.add(clause)
```

### Query: Get Source Text for Clause

```python
result = await db.execute(
    select(DocumentChunk)
    .where(DocumentChunk.id == clause.chunk_id)
)
source_chunk = result.scalar_one_or_none()

if source_chunk:
    print(f"Source (page {source_chunk.page_number}):")
    print(source_chunk.content)
```

### Query: Get Source with Context

```python
# Get the chunk and surrounding chunks
result = await db.execute(
    select(DocumentChunk)
    .where(DocumentChunk.file_id == source_chunk.file_id)
    .where(DocumentChunk.chunk_index.between(
        source_chunk.chunk_index - 1,
        source_chunk.chunk_index + 1
    ))
    .order_by(DocumentChunk.chunk_index)
)
context_chunks = result.scalars().all()
```

### Query: Get File Info for Clause

```python
result = await db.execute(
    select(CaseFile)
    .join(DocumentChunk, CaseFile.id == DocumentChunk.file_id)
    .where(DocumentChunk.id == clause.chunk_id)
)
source_file = result.scalar_one_or_none()

if source_file:
    print(f"Source: {source_file.filename}")
```

---

## Traceability Chain

Full chain from extracted entity to source file:

```
Clause
  │
  ▼ chunk_id
DocumentChunk
  │
  ▼ file_id
CaseFile
  │
  ▼ case_id
Case
```

### Query: Full Trace

```python
result = await db.execute(
    select(Clause, DocumentChunk, CaseFile, Case)
    .join(DocumentChunk, Clause.chunk_id == DocumentChunk.id)
    .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
    .join(Case, CaseFile.case_id == Case.id)
    .where(Clause.id == clause_id)
)
clause, chunk, file, case = result.one()
```

---

## Multimodal Traceability

For image/table chunks, additional context is available:

```python
if chunk.content_type in ("image", "table", "chart"):
    print(f"Type: {chunk.content_type}")
    print(f"Caption: {chunk.caption}")
    print(f"Description: {chunk.description}")
    if chunk.image_data:
        # Binary image data available
        pass
```

---

## Chat Message References

Chat messages track file references via JSON:

```python
class ChatMessage(Base):
    references: Mapped[Optional[dict]] = mapped_column(JSON)
```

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

### Query: Get Chunks Used in Response

```python
if message.references and "file_references" in message.references:
    for ref in message.references["file_references"]:
        chunk_ids = ref.get("chunk_ids", [])
        result = await db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.id.in_(chunk_ids))
        )
        chunks = result.scalars().all()
```

---

## Handling Orphaned Entities

When source chunks are deleted, entities become orphaned:

### Find Orphaned Clauses

```sql
SELECT c.id, c.text
FROM clauses c
WHERE c.chunk_id IS NULL;
```

### Find Clauses with Missing Chunks

```python
# Clauses that had chunk_id but chunk was deleted
result = await db.execute(
    select(Clause)
    .where(
        Clause.chunk_id.is_(None),
        Clause.page_number.isnot(None)  # Had page number means had source
    )
)
orphaned = result.scalars().all()
```

---

## Re-linking After Re-indexing

When a file is re-indexed, chunk IDs change. To re-link:

1. **By content match**: Match extracted text to chunk content
2. **By page number**: Match page_number to chunk page_number
3. **By section**: Match section reference to chunk section

```python
# Attempt to re-link by content similarity
for clause in orphaned_clauses:
    result = await db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.file_id == file_id)
        .where(DocumentChunk.content.contains(clause.text[:100]))
    )
    matching_chunk = result.scalar_one_or_none()
    if matching_chunk:
        clause.chunk_id = matching_chunk.id
```

---

## Best Practices

### 1. Always Store chunk_id When Available

```python
# Good
clause = Clause(
    contract_id=contract.id,
    text=text,
    chunk_id=source_chunk.id,  # Enable traceability
    page_number=source_chunk.page_number,
)

# Less useful
clause = Clause(
    contract_id=contract.id,
    text=text,
    # No chunk_id - source lost
)
```

### 2. Preserve Page Numbers

Even if chunk_id becomes NULL, page_number helps locate source:

```python
clause = Clause(
    contract_id=contract.id,
    text=text,
    chunk_id=source_chunk.id,
    page_number=source_chunk.page_number,  # Backup reference
)
```

### 3. Store Source Text for Dates

```python
extracted_date = ExtractedDate(
    case_id=case_id,
    date_value=date,
    date_type="deadline",
    description="Filing deadline",
    source_text="Response due within 30 days of service",  # Original text
    chunk_id=chunk.id,
)
```

---

## Related

- [Core Models](../schema/core-models.md) - DocumentChunk schema
- [Ontology Models](../schema/ontology-models.md) - Clause, ExtractedDate
- [Contract-Parties](./contract-parties.md) - Another linking pattern
- [Clause-References](./clause-references.md) - Citation linking
