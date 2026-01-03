# Contract-Party Linking

Many-to-many relationship between contracts and parties with role information.

## Location

`app/models/ontology.py` - `ContractParty` class

---

## Purpose

A single party can appear in multiple contracts with different roles:
- Same company might be "Licensor" in one contract, "Licensee" in another
- A party could be both "Buyer" and "Guarantor" in the same contract
- Tracks primary vs. secondary parties per role

---

## Schema

### ContractParty Association Table

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UUID | PK | Association ID |
| `contract_id` | UUID | FK→contracts, CASCADE | Contract |
| `party_id` | UUID | FK→parties, CASCADE | Party |
| `role` | PartyRole | enum | Role in contract |
| `role_description` | VARCHAR(255) | nullable | Role details |
| `is_primary` | BOOLEAN | default=True | Primary party? |
| `created_at` | TIMESTAMPTZ | - | Creation time |
| `updated_at` | TIMESTAMPTZ | - | Last update |

### Indexes

- `ix_contract_parties_contract_id` - Find all parties in a contract
- `ix_contract_parties_party_id` - Find all contracts for a party
- `ix_contract_parties_role` - Filter by role

---

## PartyRole Enum

```python
class PartyRole(str, Enum):
    BUYER = "buyer"
    SELLER = "seller"
    LICENSOR = "licensor"
    LICENSEE = "licensee"
    EMPLOYER = "employer"
    EMPLOYEE = "employee"
    LANDLORD = "landlord"
    TENANT = "tenant"
    LENDER = "lender"
    BORROWER = "borrower"
    SERVICE_PROVIDER = "service_provider"
    CLIENT = "client"
    FRANCHISOR = "franchisor"
    FRANCHISEE = "franchisee"
    DISCLOSING_PARTY = "disclosing_party"
    RECEIVING_PARTY = "receiving_party"
    GUARANTOR = "guarantor"
    INDEMNITOR = "indemnitor"
    INDEMNITEE = "indemnitee"
    OTHER = "other"
```

---

## SQLAlchemy Relationships

### From Contract

```python
class Contract(Base):
    parties: Mapped[List["ContractParty"]] = relationship(
        "ContractParty",
        back_populates="contract",
        cascade="all, delete-orphan"
    )
```

### From Party

```python
class Party(Base):
    contract_associations: Mapped[List["ContractParty"]] = relationship(
        "ContractParty",
        back_populates="party",
        cascade="all, delete-orphan"
    )
```

### From ContractParty

```python
class ContractParty(Base):
    contract: Mapped["Contract"] = relationship("Contract", back_populates="parties")
    party: Mapped["Party"] = relationship("Party", back_populates="contract_associations")
```

---

## Usage Patterns

### During Extraction

From `app/services/extraction/extractor.py`:

```python
# Create party first
party = Party(
    case_id=case_id,
    name=p_data.get("name", "Unknown Party"),
    entity_type=self._parse_entity_type(p_data.get("entity_type")),
)
db.add(party)
await db.flush()

# Then create the contract-party association
contract_party = ContractParty(
    contract_id=contract.id,
    party_id=party.id,
    role=self._parse_party_role(p_data.get("role")),
)
db.add(contract_party)
```

### Query: All Parties in a Contract

```python
# Get all parties for a contract
result = await db.execute(
    select(Party, ContractParty.role)
    .join(ContractParty, Party.id == ContractParty.party_id)
    .where(ContractParty.contract_id == contract_id)
)
parties_with_roles = result.all()
```

### Query: All Contracts for a Party

```python
# Get all contracts a party is involved in
result = await db.execute(
    select(Contract, ContractParty.role)
    .join(ContractParty, Contract.id == ContractParty.contract_id)
    .where(ContractParty.party_id == party_id)
)
contracts_with_roles = result.all()
```

### Query: Find Counterparties

```python
# Find all parties with opposite roles in the same contract
result = await db.execute(
    select(Party, ContractParty.role)
    .join(ContractParty, Party.id == ContractParty.party_id)
    .where(
        ContractParty.contract_id == contract_id,
        ContractParty.role != my_role
    )
)
counterparties = result.all()
```

---

## Cascade Behavior

| Action | Result |
|--------|--------|
| Delete Contract | All ContractParty records deleted |
| Delete Party | All ContractParty records deleted |
| Delete ContractParty | Only association deleted |

---

## Best Practices

### 1. Always Specify Role

```python
# Good
contract_party = ContractParty(
    contract_id=contract.id,
    party_id=party.id,
    role=PartyRole.BUYER,  # Explicit role
)

# Avoid
contract_party = ContractParty(
    contract_id=contract.id,
    party_id=party.id,
    # role defaults to OTHER
)
```

### 2. Use is_primary for Multiple Parties

When multiple parties share the same role:

```python
# Primary buyer
cp1 = ContractParty(
    contract_id=contract.id,
    party_id=primary_buyer.id,
    role=PartyRole.BUYER,
    is_primary=True,
)

# Secondary buyer
cp2 = ContractParty(
    contract_id=contract.id,
    party_id=secondary_buyer.id,
    role=PartyRole.BUYER,
    is_primary=False,
)
```

### 3. Use role_description for Non-Standard Roles

```python
contract_party = ContractParty(
    contract_id=contract.id,
    party_id=party.id,
    role=PartyRole.OTHER,
    role_description="Technology Advisor",  # Custom description
)
```

---

## Related

- [Ontology Models](../schema/ontology-models.md) - Full schema
- [Enums](../schema/enums.md) - PartyRole values
- [Clause-References](./clause-references.md) - Another linking pattern
