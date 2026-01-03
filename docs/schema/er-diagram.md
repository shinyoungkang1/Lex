# Entity Relationship Diagram

Visual representation of database relationships.

---

## Full Schema Diagram

```mermaid
erDiagram
    %% Core Models
    users ||--o{ cases : owns
    users ||--o{ chat_sessions : has

    cases ||--o{ case_files : contains
    cases ||--o{ chat_sessions : "associated with"
    cases ||--o{ contracts : has
    cases ||--o{ parties : has
    cases ||--o{ extracted_dates : has

    case_files ||--o{ document_chunks : "chunked into"
    case_files ||--o| contracts : "source for"

    %% Chat
    chat_sessions ||--o{ chat_messages : contains
    chat_sessions ||--o| generated_documents : produces

    %% Ontology
    contracts ||--o{ contract_parties : has
    contracts ||--o{ clauses : contains
    contracts ||--o{ obligations : defines
    contracts ||--o{ extracted_dates : has

    parties ||--o{ contract_parties : "linked via"

    clauses ||--o{ clause_legal_references : cites
    clauses ||--o{ obligations : creates
    clauses }o--o| document_chunks : "sourced from"

    legal_references ||--o{ clause_legal_references : "cited by"

    obligations }o--o| parties : "obligor"
    obligations }o--o| parties : "obligee"

    extracted_dates }o--o| document_chunks : "sourced from"

    %% Generated docs
    generated_documents }o--|| cases : "belongs to"
    generated_documents }o--o| generated_documents : "version of"

    %% Entity definitions
    users {
        uuid id PK
        string email UK
        string name
        string hashed_password
        boolean is_active
        boolean is_verified
        timestamp created_at
        timestamp updated_at
    }

    cases {
        uuid id PK
        uuid owner_id FK
        string title
        string case_number
        string court
        string judge
        string client
        string matter_type
        string status
        json parties
        json key_dates
        array tags
        text notes
        timestamp last_indexed_at
        int chunk_count
    }

    case_files {
        uuid id PK
        uuid case_id FK
        string filename
        string filepath
        string category
        string subcategory
        string file_type
        int file_size
        string mime_type
        text source_url
        boolean is_indexed
        int chunk_count
    }

    document_chunks {
        uuid id PK
        uuid file_id FK
        int chunk_index
        text content
        int page_number
        string content_type
        bytea image_data
        vector embedding
        string section
        json chunk_metadata
    }

    chat_sessions {
        uuid id PK
        uuid user_id FK
        uuid case_id FK
        string title
        boolean is_active
        json pending_clarification
    }

    chat_messages {
        uuid id PK
        uuid session_id FK
        string role
        text content
        string message_type
        float confidence
        boolean web_search_used
        array sources
        json references
    }

    generated_documents {
        uuid id PK
        uuid case_id FK
        uuid session_id FK
        string title
        string document_type
        string file_format
        string filepath
        int version
        uuid parent_id FK
    }

    contracts {
        uuid id PK
        uuid case_id FK
        uuid file_id FK
        string title
        enum contract_type
        string contract_number
        date effective_date
        date expiration_date
        boolean auto_renewal
        string governing_law
        float total_value
        string status
        json risk_assessment
    }

    parties {
        uuid id PK
        uuid case_id FK
        string name
        enum entity_type
        array aliases
        string tax_id
        text address
        json custom_attributes
    }

    contract_parties {
        uuid id PK
        uuid contract_id FK
        uuid party_id FK
        enum role
        string role_description
        boolean is_primary
    }

    clauses {
        uuid id PK
        uuid contract_id FK
        uuid chunk_id FK
        enum category
        string section_reference
        string title
        text text
        int page_number
        text plain_english
        enum risk_level
        text risk_explanation
    }

    obligations {
        uuid id PK
        uuid contract_id FK
        uuid source_clause_id FK
        uuid obligor_party_id FK
        uuid obligee_party_id FK
        enum obligation_type
        text description
        date due_date
        boolean is_recurring
        float amount
        string status
    }

    legal_references {
        uuid id PK
        string citation UK
        enum source_type
        string title
        string court
        string jurisdiction
        date decision_date
        text summary
        boolean is_verified
    }

    clause_legal_references {
        uuid id PK
        uuid clause_id FK
        uuid legal_reference_id FK
        string relationship_type
        float relevance_score
        text context
    }

    extracted_dates {
        uuid id PK
        uuid case_id FK
        uuid contract_id FK
        uuid chunk_id FK
        date date_value
        string date_type
        text description
        boolean is_critical
    }
```

---

## Core Data Flow

```
User
 │
 └──► Case
       │
       ├──► CaseFile ──► DocumentChunk (RAG)
       │
       ├──► ChatSession ──► ChatMessage
       │
       └──► Contract ──┬──► Clause ──► Obligation
                       │
                       └──► ContractParty ◄──► Party
```

---

## Relationship Summary

### One-to-Many (Parent → Children)

| Parent | Child | Cascade |
|--------|-------|---------|
| `users` | `cases` | CASCADE |
| `users` | `chat_sessions` | CASCADE |
| `cases` | `case_files` | CASCADE |
| `cases` | `chat_sessions` | SET NULL |
| `cases` | `contracts` | CASCADE |
| `cases` | `parties` | CASCADE |
| `cases` | `extracted_dates` | CASCADE |
| `case_files` | `document_chunks` | CASCADE |
| `chat_sessions` | `chat_messages` | CASCADE |
| `contracts` | `contract_parties` | CASCADE |
| `contracts` | `clauses` | CASCADE |
| `contracts` | `obligations` | CASCADE |
| `clauses` | `obligations` | SET NULL |
| `clauses` | `clause_legal_references` | CASCADE |
| `legal_references` | `clause_legal_references` | CASCADE |
| `parties` | `contract_parties` | CASCADE |

### Many-to-Many (via Association Tables)

| Table A | Association | Table B |
|---------|-------------|---------|
| `contracts` | `contract_parties` | `parties` |
| `clauses` | `clause_legal_references` | `legal_references` |

### Optional References (SET NULL on delete)

| From | To | Purpose |
|------|-----|---------|
| `contracts.file_id` | `case_files` | Source document |
| `clauses.chunk_id` | `document_chunks` | Source chunk |
| `extracted_dates.chunk_id` | `document_chunks` | Source chunk |
| `extracted_dates.contract_id` | `contracts` | Related contract |
| `obligations.obligor_party_id` | `parties` | Who owes |
| `obligations.obligee_party_id` | `parties` | Who receives |
| `generated_documents.parent_id` | `generated_documents` | Version chain |

---

## Index Summary

### Primary Indexes (40+)

| Table | Index | Type | Purpose |
|-------|-------|------|---------|
| `users` | `ix_users_email` | BTREE | Email lookup |
| `cases` | `ix_cases_title_search` | GIN (trigram) | Fuzzy search |
| `case_files` | `ix_case_files_case_id` | BTREE | Case lookup |
| `document_chunks` | HNSW | halfvec | Vector similarity |
| `document_chunks` | GIN | tsvector | Full-text search |
| `parties` | `ix_parties_name_trgm` | GIN (trigram) | Fuzzy name match |
| `contracts` | `ix_contracts_expiration_date` | BTREE | Deadline tracking |

### Unique Constraints

| Table | Column(s) |
|-------|-----------|
| `users` | `email` |
| `legal_references` | `citation` |

---

## Related

- [Core Models](./core-models.md) - Detailed column info
- [Ontology Models](./ontology-models.md) - Legal entities
- [Enums](./enums.md) - Enumerated types
