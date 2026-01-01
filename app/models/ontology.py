"""
Legal Ontology Models - Structured entity types for knowledge graph.

Three-Layer Schema:
- Layer 1: Fixed core types (Contract, Party, Clause, Obligation, LegalReference)
- Layer 2: Enumerated categories with extensibility (ClauseCategory, PartyRole, etc.)
- Layer 3: Dynamic/LLM-interpreted fields (JSON for flexible extraction)
"""

import uuid
from datetime import datetime, date
from typing import Optional, List
from enum import Enum

from sqlalchemy import (
    String, Text, Boolean, Float, Integer, Date,
    ForeignKey, JSON, Index, Enum as SQLEnum
)
from sqlalchemy.dialects.postgresql import UUID, TIMESTAMP, ARRAY
from sqlalchemy.orm import relationship, Mapped, mapped_column

from app.models.database import Base, TimestampMixin, generate_uuid7


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2: ENUMERATED CATEGORIES
# ═══════════════════════════════════════════════════════════════════════════════

class ContractType(str, Enum):
    """Types of contracts."""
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


class PartyRole(str, Enum):
    """Roles a party can have in a contract."""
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


class EntityType(str, Enum):
    """Types of legal entities."""
    INDIVIDUAL = "individual"
    CORPORATION = "corporation"
    LLC = "llc"
    PARTNERSHIP = "partnership"
    SOLE_PROPRIETORSHIP = "sole_proprietorship"
    TRUST = "trust"
    GOVERNMENT = "government"
    NON_PROFIT = "non_profit"
    OTHER = "other"


class ClauseCategory(str, Enum):
    """
    Clause categories based on CUAD dataset (41 types) + extensions.
    See: https://www.atticusprojectai.org/cuad
    """
    # CUAD Categories
    DOCUMENT_NAME = "document_name"
    PARTIES = "parties"
    AGREEMENT_DATE = "agreement_date"
    EFFECTIVE_DATE = "effective_date"
    EXPIRATION_DATE = "expiration_date"
    RENEWAL_TERM = "renewal_term"
    NOTICE_PERIOD_TO_TERMINATE = "notice_period_to_terminate"
    GOVERNING_LAW = "governing_law"
    MOST_FAVORED_NATION = "most_favored_nation"
    NON_COMPETE = "non_compete"
    EXCLUSIVITY = "exclusivity"
    NO_SOLICITATION = "no_solicitation"
    COMPETITIVE_RESTRICTION = "competitive_restriction"
    ANTI_ASSIGNMENT = "anti_assignment"
    CHANGE_OF_CONTROL = "change_of_control"
    AUDIT_RIGHTS = "audit_rights"
    UNCAPPED_LIABILITY = "uncapped_liability"
    CAP_ON_LIABILITY = "cap_on_liability"
    LIQUIDATED_DAMAGES = "liquidated_damages"
    TERMINATION_FOR_CONVENIENCE = "termination_for_convenience"
    ROFR_ROFO_ROFN = "rofr_rofo_rofn"  # Right of First Refusal/Offer/Negotiation
    INSURANCE = "insurance"
    PRICE_RESTRICTIONS = "price_restrictions"
    MINIMUM_COMMITMENT = "minimum_commitment"
    VOLUME_RESTRICTION = "volume_restriction"
    IP_OWNERSHIP = "ip_ownership"
    LICENSE_GRANT = "license_grant"
    NON_TRANSFERABLE_LICENSE = "non_transferable_license"
    AFFILIATE_LICENSE = "affiliate_license"
    UNLIMITED_LICENSE = "unlimited_license"
    JOINT_IP_OWNERSHIP = "joint_ip_ownership"
    WARRANTY_DURATION = "warranty_duration"
    POST_TERMINATION_SERVICES = "post_termination_services"
    # Additional categories
    INDEMNIFICATION = "indemnification"
    LIMITATION_OF_LIABILITY = "limitation_of_liability"
    CONFIDENTIALITY = "confidentiality"
    DATA_PROTECTION = "data_protection"
    FORCE_MAJEURE = "force_majeure"
    DISPUTE_RESOLUTION = "dispute_resolution"
    ARBITRATION = "arbitration"
    SEVERABILITY = "severability"
    ENTIRE_AGREEMENT = "entire_agreement"
    AMENDMENT = "amendment"
    WAIVER = "waiver"
    NOTICES = "notices"
    PAYMENT_TERMS = "payment_terms"
    REPRESENTATIONS_WARRANTIES = "representations_warranties"
    COVENANTS = "covenants"
    DEFINITIONS = "definitions"
    RECITALS = "recitals"
    OTHER = "other"


class ObligationType(str, Enum):
    """Types of contractual obligations."""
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


class RiskLevel(str, Enum):
    """Risk assessment levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class LegalSourceType(str, Enum):
    """Types of legal sources."""
    CASE_LAW = "case_law"
    STATUTE = "statute"
    REGULATION = "regulation"
    ADMINISTRATIVE_RULING = "administrative_ruling"
    TREATY = "treaty"
    SECONDARY_SOURCE = "secondary_source"
    OTHER = "other"


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1: CORE ENTITY MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class Contract(Base, TimestampMixin):
    """
    A legal contract/agreement.

    Represents any binding agreement between parties.
    Links to the source CaseFile and contains structured metadata.
    """
    __tablename__ = "contracts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Link to source
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
    )
    file_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("case_files.id", ondelete="SET NULL"),
    )

    # Contract identification
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    contract_type: Mapped[ContractType] = mapped_column(
        SQLEnum(ContractType),
        default=ContractType.OTHER,
    )
    contract_number: Mapped[Optional[str]] = mapped_column(String(100))

    # Key dates
    effective_date: Mapped[Optional[date]] = mapped_column(Date)
    execution_date: Mapped[Optional[date]] = mapped_column(Date)
    expiration_date: Mapped[Optional[date]] = mapped_column(Date)

    # Renewal info
    auto_renewal: Mapped[bool] = mapped_column(Boolean, default=False)
    renewal_term_days: Mapped[Optional[int]] = mapped_column(Integer)
    notice_period_days: Mapped[Optional[int]] = mapped_column(Integer)

    # Governing law
    governing_law: Mapped[Optional[str]] = mapped_column(String(100))
    jurisdiction: Mapped[Optional[str]] = mapped_column(String(100))
    venue: Mapped[Optional[str]] = mapped_column(String(255))

    # Financial terms
    total_value: Mapped[Optional[float]] = mapped_column(Float)
    currency: Mapped[Optional[str]] = mapped_column(String(3))  # ISO 4217

    # Status
    status: Mapped[str] = mapped_column(String(50), default="active")

    # Layer 3: Dynamic/LLM-interpreted fields
    extracted_summary: Mapped[Optional[str]] = mapped_column(Text)
    risk_assessment: Mapped[Optional[dict]] = mapped_column(JSON)
    custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)
    extraction_metadata: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    parties: Mapped[List["ContractParty"]] = relationship(
        "ContractParty",
        back_populates="contract",
        cascade="all, delete-orphan"
    )
    clauses: Mapped[List["Clause"]] = relationship(
        "Clause",
        back_populates="contract",
        cascade="all, delete-orphan"
    )
    obligations: Mapped[List["Obligation"]] = relationship(
        "Obligation",
        back_populates="contract",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_contracts_case_id", "case_id"),
        Index("ix_contracts_file_id", "file_id"),
        Index("ix_contracts_type", "contract_type"),
        Index("ix_contracts_effective_date", "effective_date"),
        Index("ix_contracts_expiration_date", "expiration_date"),
        Index("ix_contracts_status", "status"),
    )


class Party(Base, TimestampMixin):
    """
    A legal entity (person or organization) that can be party to contracts.

    This is a canonical entity - the same party may appear in multiple contracts.
    """
    __tablename__ = "parties"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Link to case (for scoping)
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Party identification
    name: Mapped[str] = mapped_column(String(500), nullable=False)
    entity_type: Mapped[EntityType] = mapped_column(
        SQLEnum(EntityType),
        default=EntityType.OTHER,
    )

    # Additional identifiers
    aliases: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String))
    tax_id: Mapped[Optional[str]] = mapped_column(String(50))
    registration_number: Mapped[Optional[str]] = mapped_column(String(100))

    # Contact info
    address: Mapped[Optional[str]] = mapped_column(Text)
    jurisdiction_of_organization: Mapped[Optional[str]] = mapped_column(String(100))

    # Layer 3: Dynamic fields
    custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    contract_associations: Mapped[List["ContractParty"]] = relationship(
        "ContractParty",
        back_populates="party",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_parties_case_id", "case_id"),
        Index("ix_parties_name", "name"),
        Index("ix_parties_entity_type", "entity_type"),
        # Trigram index for fuzzy name matching
        Index("ix_parties_name_trgm", "name", postgresql_using='gin', postgresql_ops={"name": "gin_trgm_ops"}),
    )


class ContractParty(Base, TimestampMixin):
    """
    Association table linking contracts to parties with role information.

    A party can have different roles in different contracts.
    """
    __tablename__ = "contract_parties"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    contract_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("contracts.id", ondelete="CASCADE"),
        nullable=False,
    )
    party_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("parties.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Role in this contract
    role: Mapped[PartyRole] = mapped_column(
        SQLEnum(PartyRole),
        default=PartyRole.OTHER,
    )
    role_description: Mapped[Optional[str]] = mapped_column(String(255))

    # Is this the primary party in this role?
    is_primary: Mapped[bool] = mapped_column(Boolean, default=True)

    # Relationships
    contract: Mapped["Contract"] = relationship("Contract", back_populates="parties")
    party: Mapped["Party"] = relationship("Party", back_populates="contract_associations")

    __table_args__ = (
        Index("ix_contract_parties_contract_id", "contract_id"),
        Index("ix_contract_parties_party_id", "party_id"),
        Index("ix_contract_parties_role", "role"),
    )


class Clause(Base, TimestampMixin):
    """
    A clause or provision within a contract.

    Represents a distinct section of a contract with specific legal meaning.
    """
    __tablename__ = "clauses"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    contract_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("contracts.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Clause identification
    category: Mapped[ClauseCategory] = mapped_column(
        SQLEnum(ClauseCategory),
        default=ClauseCategory.OTHER,
    )
    section_reference: Mapped[Optional[str]] = mapped_column(String(50))  # e.g., "5.2(a)"
    title: Mapped[Optional[str]] = mapped_column(String(255))

    # Content
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer)

    # Source chunk reference
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="SET NULL"),
    )

    # Layer 3: Analysis results
    plain_english: Mapped[Optional[str]] = mapped_column(Text)
    risk_level: Mapped[Optional[RiskLevel]] = mapped_column(SQLEnum(RiskLevel))
    risk_explanation: Mapped[Optional[str]] = mapped_column(Text)
    is_standard: Mapped[Optional[bool]] = mapped_column(Boolean)
    market_comparison: Mapped[Optional[str]] = mapped_column(Text)
    custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    contract: Mapped["Contract"] = relationship("Contract", back_populates="clauses")
    obligations: Mapped[List["Obligation"]] = relationship(
        "Obligation",
        back_populates="source_clause",
        cascade="all, delete-orphan"
    )
    legal_references: Mapped[List["ClauseLegalReference"]] = relationship(
        "ClauseLegalReference",
        back_populates="clause",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_clauses_contract_id", "contract_id"),
        Index("ix_clauses_category", "category"),
        Index("ix_clauses_risk_level", "risk_level"),
        Index("ix_clauses_chunk_id", "chunk_id"),
    )


class Obligation(Base, TimestampMixin):
    """
    A contractual obligation or duty.

    Represents something a party must do (or refrain from doing).
    """
    __tablename__ = "obligations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    contract_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("contracts.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_clause_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("clauses.id", ondelete="SET NULL"),
    )

    # Obligation details
    obligation_type: Mapped[ObligationType] = mapped_column(
        SQLEnum(ObligationType),
        default=ObligationType.OTHER,
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)

    # Who owes what to whom
    obligor_party_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("parties.id", ondelete="SET NULL"),
    )
    obligee_party_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("parties.id", ondelete="SET NULL"),
    )

    # Timing
    due_date: Mapped[Optional[date]] = mapped_column(Date)
    is_recurring: Mapped[bool] = mapped_column(Boolean, default=False)
    recurrence_pattern: Mapped[Optional[str]] = mapped_column(String(100))

    # Conditions
    condition: Mapped[Optional[str]] = mapped_column(Text)
    trigger_event: Mapped[Optional[str]] = mapped_column(Text)

    # Financial
    amount: Mapped[Optional[float]] = mapped_column(Float)
    currency: Mapped[Optional[str]] = mapped_column(String(3))

    # Status tracking
    status: Mapped[str] = mapped_column(String(50), default="pending")

    # Layer 3: Dynamic fields
    custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    contract: Mapped["Contract"] = relationship("Contract", back_populates="obligations")
    source_clause: Mapped[Optional["Clause"]] = relationship("Clause", back_populates="obligations")

    __table_args__ = (
        Index("ix_obligations_contract_id", "contract_id"),
        Index("ix_obligations_type", "obligation_type"),
        Index("ix_obligations_due_date", "due_date"),
        Index("ix_obligations_obligor", "obligor_party_id"),
        Index("ix_obligations_obligee", "obligee_party_id"),
        Index("ix_obligations_status", "status"),
    )


class LegalReference(Base, TimestampMixin):
    """
    A reference to external legal authority.

    Represents case law, statutes, regulations, etc.
    """
    __tablename__ = "legal_references"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Reference identification
    citation: Mapped[str] = mapped_column(String(500), nullable=False)
    source_type: Mapped[LegalSourceType] = mapped_column(
        SQLEnum(LegalSourceType),
        default=LegalSourceType.OTHER,
    )

    # Details
    title: Mapped[Optional[str]] = mapped_column(String(500))
    court: Mapped[Optional[str]] = mapped_column(String(255))
    jurisdiction: Mapped[Optional[str]] = mapped_column(String(100))
    decision_date: Mapped[Optional[date]] = mapped_column(Date)

    # Full text or summary
    summary: Mapped[Optional[str]] = mapped_column(Text)
    key_holdings: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String))

    # Verification
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    verification_source: Mapped[Optional[str]] = mapped_column(Text)
    url: Mapped[Optional[str]] = mapped_column(Text)

    # Layer 3: Dynamic fields
    custom_attributes: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    clause_references: Mapped[List["ClauseLegalReference"]] = relationship(
        "ClauseLegalReference",
        back_populates="legal_reference",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_legal_references_citation", "citation"),
        Index("ix_legal_references_source_type", "source_type"),
        Index("ix_legal_references_jurisdiction", "jurisdiction"),
        # Unique constraint on citation to avoid duplicates
        Index("ix_legal_references_citation_unique", "citation", unique=True),
    )


class ClauseLegalReference(Base, TimestampMixin):
    """
    Association between clauses and legal references.

    Tracks which legal authorities are cited by or relevant to clauses.
    """
    __tablename__ = "clause_legal_references"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    clause_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("clauses.id", ondelete="CASCADE"),
        nullable=False,
    )
    legal_reference_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("legal_references.id", ondelete="CASCADE"),
        nullable=False,
    )

    # How is this reference related?
    relationship_type: Mapped[str] = mapped_column(String(50), default="cites")
    relevance_score: Mapped[Optional[float]] = mapped_column(Float)
    context: Mapped[Optional[str]] = mapped_column(Text)

    # Relationships
    clause: Mapped["Clause"] = relationship("Clause", back_populates="legal_references")
    legal_reference: Mapped["LegalReference"] = relationship("LegalReference", back_populates="clause_references")

    __table_args__ = (
        Index("ix_clause_legal_refs_clause_id", "clause_id"),
        Index("ix_clause_legal_refs_ref_id", "legal_reference_id"),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# EXTRACTED DATE MODEL (for deadline tracking)
# ═══════════════════════════════════════════════════════════════════════════════

class ExtractedDate(Base, TimestampMixin):
    """
    A date extracted from documents with context.

    Used for deadline tracking and timeline generation.
    """
    __tablename__ = "extracted_dates"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Source
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
    )
    contract_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("contracts.id", ondelete="SET NULL"),
    )
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="SET NULL"),
    )

    # Date info
    date_value: Mapped[date] = mapped_column(Date, nullable=False)
    date_type: Mapped[str] = mapped_column(String(50), nullable=False)  # deadline, effective, expiration, etc.
    description: Mapped[str] = mapped_column(Text, nullable=False)

    # Context
    source_text: Mapped[Optional[str]] = mapped_column(Text)
    is_recurring: Mapped[bool] = mapped_column(Boolean, default=False)
    recurrence_pattern: Mapped[Optional[str]] = mapped_column(String(100))

    # Reminder settings
    reminder_days_before: Mapped[Optional[int]] = mapped_column(Integer)
    is_critical: Mapped[bool] = mapped_column(Boolean, default=False)

    __table_args__ = (
        Index("ix_extracted_dates_case_id", "case_id"),
        Index("ix_extracted_dates_date_value", "date_value"),
        Index("ix_extracted_dates_type", "date_type"),
        Index("ix_extracted_dates_contract_id", "contract_id"),
    )
