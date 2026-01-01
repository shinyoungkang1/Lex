"""
Pydantic Schemas for Legal Ontology entities.

These schemas are used for:
- API request/response validation
- Entity extraction output formatting
- Graph node serialization
"""

from datetime import datetime, date
from typing import Optional, List, Any
from uuid import UUID
from pydantic import BaseModel, Field, ConfigDict

from app.models.ontology import (
    ContractType,
    PartyRole,
    EntityType,
    ClauseCategory,
    ObligationType,
    RiskLevel,
    LegalSourceType,
)


# ═══════════════════════════════════════════════════════════════════════════════
# BASE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class OntologyTimestampSchema(BaseModel):
    """Base schema with timestamp fields."""
    created_at: datetime
    updated_at: datetime


# ═══════════════════════════════════════════════════════════════════════════════
# PARTY SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class PartyBase(BaseModel):
    """Base party schema."""
    name: str
    entity_type: EntityType = EntityType.OTHER
    aliases: Optional[List[str]] = None
    tax_id: Optional[str] = None
    registration_number: Optional[str] = None
    address: Optional[str] = None
    jurisdiction_of_organization: Optional[str] = None


class PartyCreate(PartyBase):
    """Schema for creating a party."""
    case_id: UUID
    custom_attributes: Optional[dict] = None


class PartyUpdate(BaseModel):
    """Schema for updating a party."""
    name: Optional[str] = None
    entity_type: Optional[EntityType] = None
    aliases: Optional[List[str]] = None
    tax_id: Optional[str] = None
    registration_number: Optional[str] = None
    address: Optional[str] = None
    jurisdiction_of_organization: Optional[str] = None
    custom_attributes: Optional[dict] = None


class PartyResponse(PartyBase, OntologyTimestampSchema):
    """Full party response."""
    id: UUID
    case_id: UUID
    custom_attributes: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)


class PartyBrief(BaseModel):
    """Brief party info for embedding in other responses."""
    id: UUID
    name: str
    entity_type: EntityType
    role: Optional[PartyRole] = None

    model_config = ConfigDict(from_attributes=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CONTRACT SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class ContractBase(BaseModel):
    """Base contract schema."""
    title: str
    contract_type: ContractType = ContractType.OTHER
    contract_number: Optional[str] = None
    effective_date: Optional[date] = None
    execution_date: Optional[date] = None
    expiration_date: Optional[date] = None
    auto_renewal: bool = False
    renewal_term_days: Optional[int] = None
    notice_period_days: Optional[int] = None
    governing_law: Optional[str] = None
    jurisdiction: Optional[str] = None
    venue: Optional[str] = None
    total_value: Optional[float] = None
    currency: Optional[str] = None


class ContractCreate(ContractBase):
    """Schema for creating a contract."""
    case_id: UUID
    file_id: Optional[UUID] = None
    extracted_summary: Optional[str] = None
    risk_assessment: Optional[dict] = None
    custom_attributes: Optional[dict] = None


class ContractUpdate(BaseModel):
    """Schema for updating a contract."""
    title: Optional[str] = None
    contract_type: Optional[ContractType] = None
    contract_number: Optional[str] = None
    effective_date: Optional[date] = None
    execution_date: Optional[date] = None
    expiration_date: Optional[date] = None
    auto_renewal: Optional[bool] = None
    renewal_term_days: Optional[int] = None
    notice_period_days: Optional[int] = None
    governing_law: Optional[str] = None
    jurisdiction: Optional[str] = None
    venue: Optional[str] = None
    total_value: Optional[float] = None
    currency: Optional[str] = None
    status: Optional[str] = None
    extracted_summary: Optional[str] = None
    risk_assessment: Optional[dict] = None
    custom_attributes: Optional[dict] = None


class ContractResponse(ContractBase, OntologyTimestampSchema):
    """Full contract response."""
    id: UUID
    case_id: UUID
    file_id: Optional[UUID] = None
    status: str
    extracted_summary: Optional[str] = None
    risk_assessment: Optional[dict] = None
    custom_attributes: Optional[dict] = None
    extraction_metadata: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)


class ContractWithParties(ContractResponse):
    """Contract response with parties included."""
    parties: List[PartyBrief] = []


class ContractBrief(BaseModel):
    """Brief contract info."""
    id: UUID
    title: str
    contract_type: ContractType
    effective_date: Optional[date] = None
    expiration_date: Optional[date] = None
    status: str

    model_config = ConfigDict(from_attributes=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CLAUSE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class ClauseBase(BaseModel):
    """Base clause schema."""
    category: ClauseCategory = ClauseCategory.OTHER
    section_reference: Optional[str] = None
    title: Optional[str] = None
    text: str
    page_number: Optional[int] = None


class ClauseCreate(ClauseBase):
    """Schema for creating a clause."""
    contract_id: UUID
    chunk_id: Optional[UUID] = None
    plain_english: Optional[str] = None
    risk_level: Optional[RiskLevel] = None
    risk_explanation: Optional[str] = None
    is_standard: Optional[bool] = None
    market_comparison: Optional[str] = None
    custom_attributes: Optional[dict] = None


class ClauseUpdate(BaseModel):
    """Schema for updating a clause."""
    category: Optional[ClauseCategory] = None
    section_reference: Optional[str] = None
    title: Optional[str] = None
    text: Optional[str] = None
    page_number: Optional[int] = None
    plain_english: Optional[str] = None
    risk_level: Optional[RiskLevel] = None
    risk_explanation: Optional[str] = None
    is_standard: Optional[bool] = None
    market_comparison: Optional[str] = None
    custom_attributes: Optional[dict] = None


class ClauseResponse(ClauseBase, OntologyTimestampSchema):
    """Full clause response."""
    id: UUID
    contract_id: UUID
    chunk_id: Optional[UUID] = None
    plain_english: Optional[str] = None
    risk_level: Optional[RiskLevel] = None
    risk_explanation: Optional[str] = None
    is_standard: Optional[bool] = None
    market_comparison: Optional[str] = None
    custom_attributes: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)


class ClauseBrief(BaseModel):
    """Brief clause info."""
    id: UUID
    category: ClauseCategory
    section_reference: Optional[str] = None
    title: Optional[str] = None
    risk_level: Optional[RiskLevel] = None

    model_config = ConfigDict(from_attributes=True)


class ClauseAnalysis(BaseModel):
    """Detailed clause analysis output."""
    category: ClauseCategory
    section_reference: Optional[str] = None
    title: Optional[str] = None
    text: str
    plain_english: str
    risk_level: RiskLevel
    risk_explanation: str
    is_standard: bool
    market_comparison: Optional[str] = None
    key_terms: List[str] = []
    obligations_created: List[str] = []
    rights_granted: List[str] = []


# ═══════════════════════════════════════════════════════════════════════════════
# OBLIGATION SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class ObligationBase(BaseModel):
    """Base obligation schema."""
    obligation_type: ObligationType = ObligationType.OTHER
    description: str
    due_date: Optional[date] = None
    is_recurring: bool = False
    recurrence_pattern: Optional[str] = None
    condition: Optional[str] = None
    trigger_event: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None


class ObligationCreate(ObligationBase):
    """Schema for creating an obligation."""
    contract_id: UUID
    source_clause_id: Optional[UUID] = None
    obligor_party_id: Optional[UUID] = None
    obligee_party_id: Optional[UUID] = None
    custom_attributes: Optional[dict] = None


class ObligationUpdate(BaseModel):
    """Schema for updating an obligation."""
    obligation_type: Optional[ObligationType] = None
    description: Optional[str] = None
    due_date: Optional[date] = None
    is_recurring: Optional[bool] = None
    recurrence_pattern: Optional[str] = None
    condition: Optional[str] = None
    trigger_event: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    status: Optional[str] = None
    obligor_party_id: Optional[UUID] = None
    obligee_party_id: Optional[UUID] = None
    custom_attributes: Optional[dict] = None


class ObligationResponse(ObligationBase, OntologyTimestampSchema):
    """Full obligation response."""
    id: UUID
    contract_id: UUID
    source_clause_id: Optional[UUID] = None
    obligor_party_id: Optional[UUID] = None
    obligee_party_id: Optional[UUID] = None
    status: str
    custom_attributes: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)


class ObligationWithParties(ObligationResponse):
    """Obligation with party details."""
    obligor: Optional[PartyBrief] = None
    obligee: Optional[PartyBrief] = None


class ObligationBrief(BaseModel):
    """Brief obligation info."""
    id: UUID
    obligation_type: ObligationType
    description: str
    due_date: Optional[date] = None
    status: str

    model_config = ConfigDict(from_attributes=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LEGAL REFERENCE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class LegalReferenceBase(BaseModel):
    """Base legal reference schema."""
    citation: str
    source_type: LegalSourceType = LegalSourceType.OTHER
    title: Optional[str] = None
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    decision_date: Optional[date] = None
    summary: Optional[str] = None
    key_holdings: Optional[List[str]] = None


class LegalReferenceCreate(LegalReferenceBase):
    """Schema for creating a legal reference."""
    is_verified: bool = False
    verification_source: Optional[str] = None
    url: Optional[str] = None
    custom_attributes: Optional[dict] = None


class LegalReferenceUpdate(BaseModel):
    """Schema for updating a legal reference."""
    citation: Optional[str] = None
    source_type: Optional[LegalSourceType] = None
    title: Optional[str] = None
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    decision_date: Optional[date] = None
    summary: Optional[str] = None
    key_holdings: Optional[List[str]] = None
    is_verified: Optional[bool] = None
    verification_source: Optional[str] = None
    url: Optional[str] = None
    custom_attributes: Optional[dict] = None


class LegalReferenceResponse(LegalReferenceBase, OntologyTimestampSchema):
    """Full legal reference response."""
    id: UUID
    is_verified: bool
    verification_source: Optional[str] = None
    url: Optional[str] = None
    custom_attributes: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)


class LegalReferenceBrief(BaseModel):
    """Brief legal reference info."""
    id: UUID
    citation: str
    source_type: LegalSourceType
    is_verified: bool

    model_config = ConfigDict(from_attributes=True)


# ═══════════════════════════════════════════════════════════════════════════════
# EXTRACTED DATE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class ExtractedDateBase(BaseModel):
    """Base extracted date schema."""
    date_value: date
    date_type: str
    description: str
    source_text: Optional[str] = None
    is_recurring: bool = False
    recurrence_pattern: Optional[str] = None
    reminder_days_before: Optional[int] = None
    is_critical: bool = False


class ExtractedDateCreate(ExtractedDateBase):
    """Schema for creating an extracted date."""
    case_id: UUID
    contract_id: Optional[UUID] = None
    chunk_id: Optional[UUID] = None


class ExtractedDateResponse(ExtractedDateBase, OntologyTimestampSchema):
    """Full extracted date response."""
    id: UUID
    case_id: UUID
    contract_id: Optional[UUID] = None
    chunk_id: Optional[UUID] = None

    model_config = ConfigDict(from_attributes=True)


class DeadlineInfo(BaseModel):
    """Deadline information for timeline display."""
    id: UUID
    date: date
    type: str
    description: str
    contract_title: Optional[str] = None
    days_until: int
    is_critical: bool
    is_overdue: bool


# ═══════════════════════════════════════════════════════════════════════════════
# EXTRACTION SCHEMAS (for LLM output parsing)
# ═══════════════════════════════════════════════════════════════════════════════

class ExtractedParty(BaseModel):
    """Party extracted by LLM."""
    name: str
    role: PartyRole
    entity_type: EntityType
    aliases: List[str] = []
    address: Optional[str] = None


class ExtractedClause(BaseModel):
    """Clause extracted by LLM."""
    category: ClauseCategory
    section_reference: Optional[str] = None
    title: Optional[str] = None
    text: str
    page_number: Optional[int] = None
    risk_level: RiskLevel
    plain_english: str


class ExtractedObligation(BaseModel):
    """Obligation extracted by LLM."""
    obligation_type: ObligationType
    description: str
    obligor_name: Optional[str] = None
    obligee_name: Optional[str] = None
    due_date: Optional[date] = None
    is_recurring: bool = False
    recurrence_pattern: Optional[str] = None
    condition: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None


class ExtractedDate(BaseModel):
    """Date extracted by LLM."""
    date_value: date
    date_type: str
    description: str
    source_text: str
    is_critical: bool = False


class ContractExtraction(BaseModel):
    """Full contract extraction result from LLM."""
    title: str
    contract_type: ContractType
    effective_date: Optional[date] = None
    expiration_date: Optional[date] = None
    governing_law: Optional[str] = None
    jurisdiction: Optional[str] = None
    total_value: Optional[float] = None
    currency: Optional[str] = None
    summary: str
    parties: List[ExtractedParty]
    clauses: List[ExtractedClause]
    obligations: List[ExtractedObligation]
    key_dates: List[ExtractedDate]
    risk_assessment: dict


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH RELATIONSHIP SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

class GraphNode(BaseModel):
    """Generic graph node representation."""
    id: str
    label: str
    properties: dict


class GraphEdge(BaseModel):
    """Graph edge/relationship."""
    source_id: str
    target_id: str
    relationship_type: str
    properties: Optional[dict] = None


class ContractGraph(BaseModel):
    """Contract as a subgraph."""
    contract: GraphNode
    parties: List[GraphNode]
    clauses: List[GraphNode]
    obligations: List[GraphNode]
    edges: List[GraphEdge]


# ═══════════════════════════════════════════════════════════════════════════════
# LIST RESPONSES
# ═══════════════════════════════════════════════════════════════════════════════

class ContractListResponse(BaseModel):
    """List of contracts."""
    contracts: List[ContractBrief]
    total: int


class PartyListResponse(BaseModel):
    """List of parties."""
    parties: List[PartyResponse]
    total: int


class ClauseListResponse(BaseModel):
    """List of clauses."""
    clauses: List[ClauseBrief]
    total: int


class ObligationListResponse(BaseModel):
    """List of obligations."""
    obligations: List[ObligationBrief]
    total: int


class DeadlineListResponse(BaseModel):
    """List of deadlines."""
    deadlines: List[DeadlineInfo]
    total: int
    upcoming_critical: int
