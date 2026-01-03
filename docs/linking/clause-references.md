# Clause-Legal Reference Linking

Tracks which legal authorities are cited by or relevant to contract clauses.

## Location

`app/models/ontology.py` - `ClauseLegalReference` class

---

## Purpose

Links clauses to legal citations (case law, statutes, regulations) with:
- **Relationship type** - How the reference relates to the clause
- **Relevance score** - Quantified relevance (0-1)
- **Context** - Explanation of the relationship

---

## Schema

### ClauseLegalReference Association Table

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Association ID |
| `clause_id` | UUID | FK→clauses, CASCADE | Clause |
| `legal_reference_id` | UUID | FK→legal_references, CASCADE | Citation |
| `relationship_type` | VARCHAR(50) | default='cites' | How related |
| `relevance_score` | FLOAT | nullable | Relevance (0-1) |
| `context` | TEXT | nullable | Explanation |
| `created_at` | TIMESTAMPTZ | - | Creation time |
| `updated_at` | TIMESTAMPTZ | - | Last update |

### Indexes

- `ix_clause_legal_refs_clause_id` - Find references for a clause
- `ix_clause_legal_refs_ref_id` - Find clauses citing a reference

---

## LegalReference Entity

### Schema

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Reference ID |
| `citation` | VARCHAR(500) | Citation string (UNIQUE) |
| `source_type` | LegalSourceType | Type of source |
| `title` | VARCHAR(500) | Case/statute name |
| `court` | VARCHAR(255) | Court name |
| `jurisdiction` | VARCHAR(100) | Jurisdiction |
| `decision_date` | DATE | Decision date |
| `summary` | TEXT | Summary |
| `key_holdings` | VARCHAR[] | Key holdings |
| `is_verified` | BOOLEAN | Verified? |
| `url` | TEXT | Link to source |

### LegalSourceType Enum

```python
class LegalSourceType(str, Enum):
    CASE_LAW = "case_law"
    STATUTE = "statute"
    REGULATION = "regulation"
    ADMINISTRATIVE_RULING = "administrative_ruling"
    TREATY = "treaty"
    SECONDARY_SOURCE = "secondary_source"
    OTHER = "other"
```

---

## Relationship Types

| Type | Description | Example |
|------|-------------|---------|
| `cites` | Clause explicitly cites reference | "Pursuant to 17 U.S.C. § 107..." |
| `supports` | Reference supports clause interpretation | Case law validating clause |
| `contradicts` | Reference may contradict clause | Conflicting precedent |
| `relevant` | Generally relevant to clause | Related regulation |
| `defines` | Reference defines terms used | Statutory definition |
| `limits` | Reference limits clause scope | Regulatory cap |

---

## SQLAlchemy Relationships

### From Clause

```python
class Clause(Base):
    legal_references: Mapped[List["ClauseLegalReference"]] = relationship(
        "ClauseLegalReference",
        back_populates="clause",
        cascade="all, delete-orphan"
    )
```

### From LegalReference

```python
class LegalReference(Base):
    clause_references: Mapped[List["ClauseLegalReference"]] = relationship(
        "ClauseLegalReference",
        back_populates="legal_reference",
        cascade="all, delete-orphan"
    )
```

### From ClauseLegalReference

```python
class ClauseLegalReference(Base):
    clause: Mapped["Clause"] = relationship("Clause", back_populates="legal_references")
    legal_reference: Mapped["LegalReference"] = relationship(
        "LegalReference", back_populates="clause_references"
    )
```

---

## Usage Patterns

### Create Reference and Link

```python
# Create or get existing legal reference
legal_ref = LegalReference(
    citation="17 U.S.C. § 107",
    source_type=LegalSourceType.STATUTE,
    title="Fair Use Doctrine",
    jurisdiction="United States",
    summary="Permits limited use of copyrighted material...",
)
db.add(legal_ref)
await db.flush()

# Link to clause
clause_ref = ClauseLegalReference(
    clause_id=clause.id,
    legal_reference_id=legal_ref.id,
    relationship_type="cites",
    relevance_score=0.95,
    context="Clause relies on fair use exception for permitted uses.",
)
db.add(clause_ref)
```

### Query: All References for a Clause

```python
result = await db.execute(
    select(LegalReference, ClauseLegalReference.relationship_type, ClauseLegalReference.relevance_score)
    .join(ClauseLegalReference, LegalReference.id == ClauseLegalReference.legal_reference_id)
    .where(ClauseLegalReference.clause_id == clause_id)
    .order_by(ClauseLegalReference.relevance_score.desc())
)
references = result.all()
```

### Query: All Clauses Citing a Reference

```python
result = await db.execute(
    select(Clause, ClauseLegalReference.relationship_type)
    .join(ClauseLegalReference, Clause.id == ClauseLegalReference.clause_id)
    .where(ClauseLegalReference.legal_reference_id == ref_id)
)
clauses = result.all()
```

### Query: Find Contradicting References

```python
result = await db.execute(
    select(LegalReference, ClauseLegalReference.context)
    .join(ClauseLegalReference, LegalReference.id == ClauseLegalReference.legal_reference_id)
    .where(
        ClauseLegalReference.clause_id == clause_id,
        ClauseLegalReference.relationship_type == "contradicts"
    )
)
contradictions = result.all()
```

---

## Deduplication

Legal references are unique by citation:

```sql
CREATE UNIQUE INDEX ix_legal_references_citation_unique
ON legal_references(citation);
```

Before creating a new reference, check if it exists:

```python
# Check for existing reference
existing = await db.execute(
    select(LegalReference)
    .where(LegalReference.citation == citation)
)
legal_ref = existing.scalar_one_or_none()

if not legal_ref:
    legal_ref = LegalReference(citation=citation, ...)
    db.add(legal_ref)
    await db.flush()
```

---

## Cascade Behavior

| Action | Result |
|--------|--------|
| Delete Clause | All ClauseLegalReference records deleted |
| Delete LegalReference | All ClauseLegalReference records deleted |
| Delete ClauseLegalReference | Only association deleted |

---

## Best Practices

### 1. Verify Citations

```python
legal_ref = LegalReference(
    citation="123 F.3d 456 (9th Cir. 1997)",
    is_verified=True,
    verification_source="Westlaw citation verified on 2024-01-15",
    url="https://case.law/...",
)
```

### 2. Include Relevance Scores

```python
clause_ref = ClauseLegalReference(
    clause_id=clause.id,
    legal_reference_id=ref.id,
    relationship_type="supports",
    relevance_score=0.85,  # LLM-generated score
    context="Confirms enforceability of liquidated damages clause",
)
```

### 3. Use Specific Relationship Types

```python
# Specific is better than generic
clause_ref = ClauseLegalReference(
    relationship_type="limits",  # More specific than "relevant"
    context="Regulation caps penalty at 10% of contract value",
)
```

---

## Related

- [Ontology Models](../schema/ontology-models.md) - Full schema
- [Enums](../schema/enums.md) - LegalSourceType values
- [Contract-Parties](./contract-parties.md) - Another linking pattern
- [Chunk-Traceability](./chunk-traceability.md) - Source tracking
