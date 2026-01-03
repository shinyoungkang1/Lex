# Enumerated Types

All SQLAlchemy enums used in the ontology models.

## Location

`app/models/ontology.py`

---

## ContractType

Types of legal contracts.

```python
class ContractType(str, Enum):
    MASTER_SERVICE_AGREEMENT = "master_service_agreement"
    STATEMENT_OF_WORK = "statement_of_work"
    NON_DISCLOSURE_AGREEMENT = "non_disclosure_agreement"
    EMPLOYMENT_AGREEMENT = "employment_agreement"
    LICENSE_AGREEMENT = "license_agreement"
    PURCHASE_AGREEMENT = "purchase_agreement"
    LEASE_AGREEMENT = "lease_agreement"
    PARTNERSHIP_AGREEMENT = "partnership_agreement"
    MERGER_AGREEMENT = "merger_agreement"
    SETTLEMENT_AGREEMENT = "settlement_agreement"
    LOAN_AGREEMENT = "loan_agreement"
    CONSULTING_AGREEMENT = "consulting_agreement"
    DISTRIBUTION_AGREEMENT = "distribution_agreement"
    FRANCHISE_AGREEMENT = "franchise_agreement"
    JOINT_VENTURE_AGREEMENT = "joint_venture_agreement"
    OTHER = "other"
```

**Usage**: `Contract.contract_type`

---

## PartyRole

Roles a party can have in a contract.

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

**Usage**: `ContractParty.role`

---

## EntityType

Types of legal entities.

```python
class EntityType(str, Enum):
    INDIVIDUAL = "individual"
    CORPORATION = "corporation"
    LLC = "llc"
    PARTNERSHIP = "partnership"
    SOLE_PROPRIETORSHIP = "sole_proprietorship"
    TRUST = "trust"
    GOVERNMENT = "government"
    NON_PROFIT = "non_profit"
    OTHER = "other"
```

**Usage**: `Party.entity_type`

---

## ClauseCategory

Contract clause categories based on CUAD dataset + extensions.

### CUAD Categories (41 types)

Based on [CUAD dataset](https://www.atticusprojectai.org/cuad):

```python
class ClauseCategory(str, Enum):
    # Document identification
    DOCUMENT_NAME = "document_name"
    PARTIES = "parties"

    # Date-related
    AGREEMENT_DATE = "agreement_date"
    EFFECTIVE_DATE = "effective_date"
    EXPIRATION_DATE = "expiration_date"
    RENEWAL_TERM = "renewal_term"
    NOTICE_PERIOD_TO_TERMINATE = "notice_period_to_terminate"

    # Jurisdiction
    GOVERNING_LAW = "governing_law"

    # Competition/Exclusivity
    MOST_FAVORED_NATION = "most_favored_nation"
    NON_COMPETE = "non_compete"
    EXCLUSIVITY = "exclusivity"
    NO_SOLICITATION = "no_solicitation"
    COMPETITIVE_RESTRICTION = "competitive_restriction"

    # Control/Assignment
    ANTI_ASSIGNMENT = "anti_assignment"
    CHANGE_OF_CONTROL = "change_of_control"
    AUDIT_RIGHTS = "audit_rights"

    # Liability
    UNCAPPED_LIABILITY = "uncapped_liability"
    CAP_ON_LIABILITY = "cap_on_liability"
    LIQUIDATED_DAMAGES = "liquidated_damages"

    # Termination
    TERMINATION_FOR_CONVENIENCE = "termination_for_convenience"

    # Rights
    ROFR_ROFO_ROFN = "rofr_rofo_rofn"  # Right of First Refusal/Offer/Negotiation

    # Risk/Insurance
    INSURANCE = "insurance"

    # Commercial Terms
    PRICE_RESTRICTIONS = "price_restrictions"
    MINIMUM_COMMITMENT = "minimum_commitment"
    VOLUME_RESTRICTION = "volume_restriction"

    # Intellectual Property
    IP_OWNERSHIP = "ip_ownership"
    LICENSE_GRANT = "license_grant"
    NON_TRANSFERABLE_LICENSE = "non_transferable_license"
    AFFILIATE_LICENSE = "affiliate_license"
    UNLIMITED_LICENSE = "unlimited_license"
    JOINT_IP_OWNERSHIP = "joint_ip_ownership"

    # Warranty
    WARRANTY_DURATION = "warranty_duration"
    POST_TERMINATION_SERVICES = "post_termination_services"
```

### Additional Categories

Extended beyond CUAD:

```python
    # Indemnification
    INDEMNIFICATION = "indemnification"
    LIMITATION_OF_LIABILITY = "limitation_of_liability"

    # Confidentiality
    CONFIDENTIALITY = "confidentiality"
    DATA_PROTECTION = "data_protection"

    # Dispute Resolution
    FORCE_MAJEURE = "force_majeure"
    DISPUTE_RESOLUTION = "dispute_resolution"
    ARBITRATION = "arbitration"

    # Boilerplate
    SEVERABILITY = "severability"
    ENTIRE_AGREEMENT = "entire_agreement"
    AMENDMENT = "amendment"
    WAIVER = "waiver"
    NOTICES = "notices"

    # Commercial
    PAYMENT_TERMS = "payment_terms"

    # General
    REPRESENTATIONS_WARRANTIES = "representations_warranties"
    COVENANTS = "covenants"
    DEFINITIONS = "definitions"
    RECITALS = "recitals"
    OTHER = "other"
```

**Usage**: `Clause.category`

---

## ObligationType

Types of contractual obligations.

```python
class ObligationType(str, Enum):
    PAYMENT = "payment"
    DELIVERY = "delivery"
    PERFORMANCE = "performance"
    NOTICE = "notice"
    CONFIDENTIALITY = "confidentiality"
    NON_COMPETE = "non_compete"
    INDEMNIFICATION = "indemnification"
    INSURANCE = "insurance"
    REPORTING = "reporting"
    COMPLIANCE = "compliance"
    RENEWAL = "renewal"
    TERMINATION = "termination"
    OTHER = "other"
```

**Usage**: `Obligation.obligation_type`

---

## RiskLevel

Risk assessment levels for clauses.

```python
class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
```

**Usage**: `Clause.risk_level`

---

## LegalSourceType

Types of legal sources for citations.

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

**Usage**: `LegalReference.source_type`

---

## Summary Table

| Enum | Values | Used By |
|------|--------|---------|
| `ContractType` | 16 | `Contract.contract_type` |
| `PartyRole` | 20 | `ContractParty.role` |
| `EntityType` | 9 | `Party.entity_type` |
| `ClauseCategory` | 44 | `Clause.category` |
| `ObligationType` | 13 | `Obligation.obligation_type` |
| `RiskLevel` | 4 | `Clause.risk_level` |
| `LegalSourceType` | 7 | `LegalReference.source_type` |

**Total**: 7 enums, 113 values

---

## Related

- [Core Models](./core-models.md) - Users, cases, files
- [Ontology Models](./ontology-models.md) - Where enums are used
- [ER Diagram](./er-diagram.md) - Visual relationships
