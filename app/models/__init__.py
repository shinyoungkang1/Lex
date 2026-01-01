"""
Database Models - All SQLAlchemy models for the legal assistance system.
"""

from app.models.database import (
    Base,
    TimestampMixin,
    generate_uuid7,
    uuid7_to_timestamp,
    User,
    Case,
    CaseFile,
    DocumentChunk,
    ChatSession,
    ChatMessage,
    GeneratedDocument,
)

from app.models.ontology import (
    # Enums (Layer 2)
    ContractType,
    PartyRole,
    EntityType,
    ClauseCategory,
    ObligationType,
    RiskLevel,
    LegalSourceType,
    # Core Entities (Layer 1)
    Contract,
    Party,
    ContractParty,
    Clause,
    Obligation,
    LegalReference,
    ClauseLegalReference,
    ExtractedDate,
)

__all__ = [
    # Base
    "Base",
    "TimestampMixin",
    "generate_uuid7",
    "uuid7_to_timestamp",
    # User & Case
    "User",
    "Case",
    "CaseFile",
    "DocumentChunk",
    "ChatSession",
    "ChatMessage",
    "GeneratedDocument",
    # Ontology Enums
    "ContractType",
    "PartyRole",
    "EntityType",
    "ClauseCategory",
    "ObligationType",
    "RiskLevel",
    "LegalSourceType",
    # Ontology Entities
    "Contract",
    "Party",
    "ContractParty",
    "Clause",
    "Obligation",
    "LegalReference",
    "ClauseLegalReference",
    "ExtractedDate",
]
