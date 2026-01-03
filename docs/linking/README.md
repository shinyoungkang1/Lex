# Entity Linking System

How entities connect and relate in the Lex ontology.

---

## Overview

The linking system provides:
- **Many-to-many relationships** between entities
- **Role-based associations** (e.g., party roles in contracts)
- **Source traceability** to original document chunks
- **Reference tracking** for legal citations

---

## Linking Patterns

### 1. Contract-Party Linking

Contracts connect to parties through the `contract_parties` association table, which captures the role each party plays.

```
Contract ──< ContractParty >── Party
                │
                └── role (PartyRole enum)
```

See [Contract-Parties](./contract-parties.md)

### 2. Clause-Citation Linking

Clauses connect to legal references through `clause_legal_references`, tracking which citations support or relate to each clause.

```
Clause ──< ClauseLegalReference >── LegalReference
                │
                ├── relationship_type
                └── relevance_score
```

See [Clause-References](./clause-references.md)

### 3. Chunk Traceability

Extracted entities trace back to source document chunks via foreign keys:

```
DocumentChunk
    ↑
    ├── Clause.chunk_id
    └── ExtractedDate.chunk_id
```

See [Chunk-Traceability](./chunk-traceability.md)

---

## Relationship Types

### Hard Links (CASCADE delete)

When parent is deleted, children are deleted:

| Parent | Child | Association |
|--------|-------|-------------|
| `contracts` | `contract_parties` | Direct FK |
| `contracts` | `clauses` | Direct FK |
| `contracts` | `obligations` | Direct FK |
| `clauses` | `clause_legal_references` | Direct FK |

### Soft Links (SET NULL on delete)

When parent is deleted, reference becomes NULL:

| From | To | Purpose |
|------|-----|---------|
| `clauses.chunk_id` | `document_chunks` | Source tracing |
| `extracted_dates.chunk_id` | `document_chunks` | Source tracing |
| `obligations.obligor_party_id` | `parties` | Who owes |
| `obligations.obligee_party_id` | `parties` | Who receives |

---

## Data Flow

### Extraction Flow

```
Document
    │
    ▼
DocumentChunk ←─────────────────────┐
    │                                │
    ▼                                │
EntityExtractor                      │
    │                                │
    ├──► Contract                    │
    │       │                        │
    │       ├──► ContractParty ◄──► Party
    │       │                        │
    │       └──► Clause ────────────┤
    │             │                  │
    │             └──► Obligation    │
    │                                │
    └──► ExtractedDate ─────────────┘
```

### Query Flow

To find all parties in a contract:

```sql
SELECT p.name, cp.role
FROM parties p
JOIN contract_parties cp ON p.id = cp.party_id
WHERE cp.contract_id = :contract_id;
```

To find source text for a clause:

```sql
SELECT dc.content, dc.page_number
FROM clauses c
JOIN document_chunks dc ON c.chunk_id = dc.id
WHERE c.id = :clause_id;
```

---

## Documentation

- [Contract-Parties](./contract-parties.md) - Many-to-many with roles
- [Clause-References](./clause-references.md) - Citation linking
- [Chunk-Traceability](./chunk-traceability.md) - Source tracking

---

## Related

- [Schema](../schema/) - Database models
- [Ontology Models](../schema/ontology-models.md) - Entity definitions
- [ER Diagram](../schema/er-diagram.md) - Visual relationships
