# Ontology Models

Legal entity models for structured knowledge extraction.

## Location

`app/models/ontology.py`

---

## Three-Layer Schema

The ontology uses a three-layer approach:

| Layer | Description | Example |
|-------|-------------|---------|
| **Layer 1** | Fixed core types | Contract, Party, Clause |
| **Layer 2** | Enumerated categories | ContractType, PartyRole |
| **Layer 3** | Dynamic JSON fields | custom_attributes, risk_assessment |

This allows structured querying while supporting LLM-extracted flexible data.

---

## Contracts

Represents legal agreements between parties.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Contract ID |
| `case_id` | UUID | FK→cases, CASCADE | Parent case |
| `file_id` | UUID | FK→case_files, SET NULL | Source document |
| `title` | VARCHAR(500) | NOT NULL | Contract title |
| `contract_type` | ContractType | enum | Type of contract |
| `contract_number` | VARCHAR(100) | nullable | Contract number |
| `effective_date` | DATE | nullable | When effective |
| `execution_date` | DATE | nullable | When signed |
| `expiration_date` | DATE | nullable | When expires |
| `auto_renewal` | BOOLEAN | default=False | Auto-renews? |
| `renewal_term_days` | INTEGER | nullable | Renewal period |
| `notice_period_days` | INTEGER | nullable | Notice required |
| `governing_law` | VARCHAR(100) | nullable | Governing jurisdiction |
| `jurisdiction` | VARCHAR(100) | nullable | Legal jurisdiction |
| `venue` | VARCHAR(255) | nullable | Court venue |
| `total_value` | FLOAT | nullable | Contract value |
| `currency` | VARCHAR(3) | nullable | ISO 4217 code |
| `status` | VARCHAR(50) | default='active' | Contract status |
| `extracted_summary` | TEXT | nullable | LLM summary |
| `risk_assessment` | JSON | nullable | Risk analysis |
| `custom_attributes` | JSON | nullable | Flexible data |
| `extraction_metadata` | JSON | nullable | Extraction info |

### Indexes

- `ix_contracts_case_id` - Case lookup
- `ix_contracts_file_id` - File lookup
- `ix_contracts_type` - Type filtering
- `ix_contracts_effective_date` - Date queries
- `ix_contracts_expiration_date` - Expiration tracking
- `ix_contracts_status` - Status filtering

### Relationships

```
Contract >-- Case
Contract >-o CaseFile (source)
Contract --< ContractParty
Contract --< Clause
Contract --< Obligation
```

---

## Parties

Canonical legal entities (persons or organizations).

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Party ID |
| `case_id` | UUID | FK→cases, CASCADE | Scope to case |
| `name` | VARCHAR(500) | NOT NULL | Entity name |
| `entity_type` | EntityType | enum | Type of entity |
| `aliases` | VARCHAR[] | nullable | Alternative names |
| `tax_id` | VARCHAR(50) | nullable | Tax ID |
| `registration_number` | VARCHAR(100) | nullable | Corp registration |
| `address` | TEXT | nullable | Address |
| `jurisdiction_of_organization` | VARCHAR(100) | nullable | Where organized |
| `custom_attributes` | JSON | nullable | Flexible data |

### Indexes

- `ix_parties_case_id` - Case lookup
- `ix_parties_name` - Name lookup
- `ix_parties_entity_type` - Type filtering
- `ix_parties_name_trgm` - GIN trigram for fuzzy search

### Relationships

```
Party >-- Case
Party --< ContractParty
```

---

## ContractParties

Association table linking contracts to parties with roles.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Association ID |
| `contract_id` | UUID | FK→contracts, CASCADE | Contract |
| `party_id` | UUID | FK→parties, CASCADE | Party |
| `role` | PartyRole | enum | Role in contract |
| `role_description` | VARCHAR(255) | nullable | Role details |
| `is_primary` | BOOLEAN | default=True | Primary party? |

### Purpose

A party can have different roles in different contracts:
- Same company might be "Licensor" in one contract, "Licensee" in another
- Tracks primary vs. secondary parties per role

### Indexes

- `ix_contract_parties_contract_id` - Contract lookup
- `ix_contract_parties_party_id` - Party lookup
- `ix_contract_parties_role` - Role filtering

### Relationships

```
ContractParty >-- Contract
ContractParty >-- Party
```

---

## Clauses

Contract provisions with legal significance.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Clause ID |
| `contract_id` | UUID | FK→contracts, CASCADE | Parent contract |
| `category` | ClauseCategory | enum | CUAD category |
| `section_reference` | VARCHAR(50) | nullable | e.g., "5.2(a)" |
| `title` | VARCHAR(255) | nullable | Clause title |
| `text` | TEXT | NOT NULL | Full clause text |
| `page_number` | INTEGER | nullable | Page number |
| `chunk_id` | UUID | FK→document_chunks, SET NULL | Source chunk |
| `plain_english` | TEXT | nullable | LLM simplification |
| `risk_level` | RiskLevel | enum | Risk assessment |
| `risk_explanation` | TEXT | nullable | Why this risk |
| `is_standard` | BOOLEAN | nullable | Standard clause? |
| `market_comparison` | TEXT | nullable | Market analysis |
| `custom_attributes` | JSON | nullable | Flexible data |

### CUAD Categories

Based on [CUAD dataset](https://www.atticusprojectai.org/cuad) with 41+ categories including:
- Termination clauses (termination_for_convenience, notice_period_to_terminate)
- IP clauses (ip_ownership, license_grant, joint_ip_ownership)
- Liability clauses (uncapped_liability, cap_on_liability, limitation_of_liability)
- Competition clauses (non_compete, exclusivity, no_solicitation)

See [Enums](./enums.md#clausecategory) for full list.

### Indexes

- `ix_clauses_contract_id` - Contract lookup
- `ix_clauses_category` - Category filtering
- `ix_clauses_risk_level` - Risk filtering
- `ix_clauses_chunk_id` - Source traceability

### Relationships

```
Clause >-- Contract
Clause >-o DocumentChunk (source)
Clause --< Obligation
Clause --< ClauseLegalReference
```

---

## Obligations

Contractual duties and commitments.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Obligation ID |
| `contract_id` | UUID | FK→contracts, CASCADE | Contract |
| `source_clause_id` | UUID | FK→clauses, SET NULL | Source clause |
| `obligation_type` | ObligationType | enum | Type |
| `description` | TEXT | NOT NULL | Description |
| `obligor_party_id` | UUID | FK→parties, SET NULL | Who owes |
| `obligee_party_id` | UUID | FK→parties, SET NULL | Who receives |
| `due_date` | DATE | nullable | When due |
| `is_recurring` | BOOLEAN | default=False | Recurring? |
| `recurrence_pattern` | VARCHAR(100) | nullable | Recurrence pattern |
| `condition` | TEXT | nullable | Conditions |
| `trigger_event` | TEXT | nullable | Trigger |
| `amount` | FLOAT | nullable | Financial amount |
| `currency` | VARCHAR(3) | nullable | ISO 4217 |
| `status` | VARCHAR(50) | default='pending' | Status |
| `custom_attributes` | JSON | nullable | Flexible data |

### Indexes

- `ix_obligations_contract_id` - Contract lookup
- `ix_obligations_type` - Type filtering
- `ix_obligations_due_date` - Deadline queries
- `ix_obligations_obligor` - Obligor lookup
- `ix_obligations_obligee` - Obligee lookup
- `ix_obligations_status` - Status filtering

### Relationships

```
Obligation >-- Contract
Obligation >-o Clause (source)
Obligation >-o Party (obligor)
Obligation >-o Party (obligee)
```

---

## LegalReferences

External legal authorities (cases, statutes, regulations).

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Reference ID |
| `citation` | VARCHAR(500) | NOT NULL, UNIQUE | Citation string |
| `source_type` | LegalSourceType | enum | Type of source |
| `title` | VARCHAR(500) | nullable | Case/statute name |
| `court` | VARCHAR(255) | nullable | Court name |
| `jurisdiction` | VARCHAR(100) | nullable | Jurisdiction |
| `decision_date` | DATE | nullable | Decision date |
| `summary` | TEXT | nullable | Summary |
| `key_holdings` | VARCHAR[] | nullable | Key holdings |
| `is_verified` | BOOLEAN | default=False | Verified? |
| `verification_source` | TEXT | nullable | How verified |
| `url` | TEXT | nullable | Link to source |
| `custom_attributes` | JSON | nullable | Flexible data |

### Indexes

- `ix_legal_references_citation` - Citation lookup
- `ix_legal_references_source_type` - Type filtering
- `ix_legal_references_jurisdiction` - Jurisdiction filtering
- `ix_legal_references_citation_unique` - Unique constraint

### Relationships

```
LegalReference --< ClauseLegalReference
```

---

## ClauseLegalReferences

Association between clauses and legal citations.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Association ID |
| `clause_id` | UUID | FK→clauses, CASCADE | Clause |
| `legal_reference_id` | UUID | FK→legal_references, CASCADE | Citation |
| `relationship_type` | VARCHAR(50) | default='cites' | How related |
| `relevance_score` | FLOAT | nullable | Relevance (0-1) |
| `context` | TEXT | nullable | Context |

### Relationship Types

| Type | Description |
|------|-------------|
| `cites` | Clause explicitly cites reference |
| `supports` | Reference supports clause interpretation |
| `contradicts` | Reference may contradict clause |
| `relevant` | Generally relevant |

### Indexes

- `ix_clause_legal_refs_clause_id` - Clause lookup
- `ix_clause_legal_refs_ref_id` - Reference lookup

### Relationships

```
ClauseLegalReference >-- Clause
ClauseLegalReference >-- LegalReference
```

---

## ExtractedDates

Dates extracted from documents for deadline tracking.

### Schema

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Date ID |
| `case_id` | UUID | FK→cases, CASCADE | Case |
| `contract_id` | UUID | FK→contracts, SET NULL | Related contract |
| `chunk_id` | UUID | FK→document_chunks, SET NULL | Source chunk |
| `date_value` | DATE | NOT NULL | The date |
| `date_type` | VARCHAR(50) | NOT NULL | Type of date |
| `description` | TEXT | NOT NULL | Description |
| `source_text` | TEXT | nullable | Original text |
| `is_recurring` | BOOLEAN | default=False | Recurring? |
| `recurrence_pattern` | VARCHAR(100) | nullable | Pattern |
| `reminder_days_before` | INTEGER | nullable | Reminder days |
| `is_critical` | BOOLEAN | default=False | Critical? |

### Date Types

| Type | Description |
|------|-------------|
| `deadline` | Filing/response deadline |
| `effective` | Contract effective date |
| `expiration` | Contract expiration |
| `renewal` | Renewal date |
| `notice` | Notice deadline |
| `hearing` | Court hearing |
| `payment` | Payment due date |

### Indexes

- `ix_extracted_dates_case_id` - Case lookup
- `ix_extracted_dates_date_value` - Date queries
- `ix_extracted_dates_type` - Type filtering
- `ix_extracted_dates_contract_id` - Contract lookup

### Relationships

```
ExtractedDate >-- Case
ExtractedDate >-o Contract
ExtractedDate >-o DocumentChunk (source)
```

---

## Related

- [Core Models](./core-models.md) - Users, cases, files
- [Enums](./enums.md) - All enumerated types
- [ER Diagram](./er-diagram.md) - Visual relationships
- [Linking](../linking/) - Entity relationship patterns
