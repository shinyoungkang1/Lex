"""
Entity Extractor - Orchestrates extraction of structured entities from legal documents.

This module:
1. Takes raw document text
2. Sends to LLM with structured prompts
3. Parses and validates JSON responses
4. Stores extracted entities in the ontology tables
"""

import json
import logging
from typing import Optional, List, Dict, Any, Tuple
from uuid import UUID
from datetime import datetime, date
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.config import settings
from app.services.extraction.prompts import EXTRACTION_PROMPTS
from app.services.llm.gemini import GeminiClient
from app.models.ontology import (
    Contract, Party, ContractParty, Clause, Obligation,
    LegalReference, ExtractedDate,
    ContractType, PartyRole, EntityType, ClauseCategory,
    ObligationType, RiskLevel,
)
from app.models.database import CaseFile, DocumentChunk
from app.schemas.ontology import ContractExtraction

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Result from entity extraction."""
    success: bool
    contract_id: Optional[UUID] = None
    parties_count: int = 0
    clauses_count: int = 0
    obligations_count: int = 0
    dates_count: int = 0
    errors: List[str] = None
    processing_time_ms: int = 0

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class EntityExtractor:
    """
    Extracts structured legal entities from documents using LLM.

    Process:
    1. Get document text (from chunks or full document)
    2. Run extraction prompts through LLM
    3. Parse and validate JSON responses
    4. Store entities in database with relationships
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        max_text_length: int = 100000,
    ):
        """Initialize the entity extractor.

        Args:
            gemini_client: Gemini client for LLM calls
            max_text_length: Maximum document text length to process
        """
        self.gemini = gemini_client or GeminiClient()
        self.max_text_length = max_text_length

    async def extract_from_file(
        self,
        file_id: UUID,
        case_id: UUID,
        db: AsyncSession,
        full_extraction: bool = True,
    ) -> ExtractionResult:
        """
        Extract entities from a case file.

        Args:
            file_id: ID of the file to extract from
            case_id: ID of the case
            db: Database session
            full_extraction: Whether to do full extraction or quick scan

        Returns:
            ExtractionResult with counts and any errors
        """
        start_time = datetime.utcnow()
        errors = []

        try:
            # Get document text from chunks
            document_text = await self._get_document_text(file_id, db)

            if not document_text:
                return ExtractionResult(
                    success=False,
                    errors=["No document text found"]
                )

            # Truncate if too long
            if len(document_text) > self.max_text_length:
                document_text = document_text[:self.max_text_length]
                logger.warning(f"Document truncated to {self.max_text_length} chars")

            if full_extraction:
                return await self._full_extraction(
                    document_text, file_id, case_id, db, start_time
                )
            else:
                return await self._quick_extraction(
                    document_text, file_id, case_id, db, start_time
                )

        except Exception as e:
            logger.error(f"Extraction error: {e}")
            return ExtractionResult(
                success=False,
                errors=[str(e)],
                processing_time_ms=self._calc_time(start_time)
            )

    async def _full_extraction(
        self,
        document_text: str,
        file_id: UUID,
        case_id: UUID,
        db: AsyncSession,
        start_time: datetime,
    ) -> ExtractionResult:
        """Perform full multi-step extraction."""
        errors = []

        # Step 1: Extract contract overview
        logger.info("Extracting contract overview...")
        contract_data = await self._extract_contract_overview(document_text)
        if not contract_data:
            errors.append("Failed to extract contract overview")
            return ExtractionResult(
                success=False,
                errors=errors,
                processing_time_ms=self._calc_time(start_time)
            )

        # Create contract record
        contract = Contract(
            case_id=case_id,
            file_id=file_id,
            title=contract_data.get("title", "Untitled Contract"),
            contract_type=self._parse_contract_type(contract_data.get("contract_type")),
            contract_number=contract_data.get("contract_number"),
            effective_date=self._parse_date(contract_data.get("effective_date")),
            execution_date=self._parse_date(contract_data.get("execution_date")),
            expiration_date=self._parse_date(contract_data.get("expiration_date")),
            auto_renewal=contract_data.get("auto_renewal", False),
            renewal_term_days=contract_data.get("renewal_term_days"),
            notice_period_days=contract_data.get("notice_period_days"),
            governing_law=contract_data.get("governing_law"),
            jurisdiction=contract_data.get("jurisdiction"),
            venue=contract_data.get("venue"),
            total_value=contract_data.get("total_value"),
            currency=contract_data.get("currency"),
            extracted_summary=contract_data.get("summary"),
            extraction_metadata={"extraction_date": datetime.utcnow().isoformat()},
        )
        db.add(contract)
        await db.flush()

        # Step 2: Extract parties
        logger.info("Extracting parties...")
        parties_data = await self._extract_parties(document_text)
        parties_map = {}  # name -> Party for linking

        if parties_data and "parties" in parties_data:
            for p_data in parties_data["parties"]:
                party = Party(
                    case_id=case_id,
                    name=p_data.get("name", "Unknown Party"),
                    entity_type=self._parse_entity_type(p_data.get("entity_type")),
                    aliases=p_data.get("aliases"),
                    address=p_data.get("address"),
                )
                db.add(party)
                await db.flush()
                parties_map[p_data.get("name", "").lower()] = party

                # Create contract-party association
                contract_party = ContractParty(
                    contract_id=contract.id,
                    party_id=party.id,
                    role=self._parse_party_role(p_data.get("role")),
                )
                db.add(contract_party)

        # Step 3: Extract clauses
        logger.info("Extracting clauses...")
        clauses_data = await self._extract_clauses(document_text)
        clauses_count = 0

        if clauses_data and "clauses" in clauses_data:
            for c_data in clauses_data["clauses"]:
                clause = Clause(
                    contract_id=contract.id,
                    category=self._parse_clause_category(c_data.get("category")),
                    section_reference=c_data.get("section_reference"),
                    title=c_data.get("title"),
                    text=c_data.get("text", ""),
                    page_number=c_data.get("page_number"),
                    risk_level=self._parse_risk_level(c_data.get("risk_level")),
                    plain_english=c_data.get("plain_english"),
                )
                db.add(clause)
                clauses_count += 1

        # Step 4: Extract obligations
        logger.info("Extracting obligations...")
        parties_json = json.dumps([{"name": p.name} for p in parties_map.values()])
        obligations_data = await self._extract_obligations(document_text, parties_json)
        obligations_count = 0

        if obligations_data and "obligations" in obligations_data:
            for o_data in obligations_data["obligations"]:
                # Find obligor and obligee parties
                obligor_id = self._find_party_id(o_data.get("obligor_name"), parties_map)
                obligee_id = self._find_party_id(o_data.get("obligee_name"), parties_map)

                obligation = Obligation(
                    contract_id=contract.id,
                    obligation_type=self._parse_obligation_type(o_data.get("obligation_type")),
                    description=o_data.get("description", ""),
                    obligor_party_id=obligor_id,
                    obligee_party_id=obligee_id,
                    due_date=self._parse_date(o_data.get("due_date")),
                    is_recurring=o_data.get("is_recurring", False),
                    recurrence_pattern=o_data.get("recurrence_pattern"),
                    condition=o_data.get("condition"),
                    amount=o_data.get("amount"),
                    currency=o_data.get("currency"),
                )
                db.add(obligation)
                obligations_count += 1

        # Step 5: Extract dates
        logger.info("Extracting dates...")
        dates_data = await self._extract_dates(document_text)
        dates_count = 0

        if dates_data and "dates" in dates_data:
            for d_data in dates_data["dates"]:
                date_value = self._parse_date(d_data.get("date_value"))
                if date_value:
                    extracted_date = ExtractedDate(
                        case_id=case_id,
                        contract_id=contract.id,
                        date_value=date_value,
                        date_type=d_data.get("date_type", "other"),
                        description=d_data.get("description", ""),
                        source_text=d_data.get("source_text"),
                        is_critical=d_data.get("is_critical", False),
                    )
                    db.add(extracted_date)
                    dates_count += 1

        # Step 6: Risk assessment
        logger.info("Performing risk assessment...")
        clauses_json = json.dumps([
            {"category": c_data.get("category"), "text": c_data.get("text", "")[:500]}
            for c_data in (clauses_data.get("clauses", []) if clauses_data else [])
        ])
        risk_data = await self._extract_risk_assessment(document_text, clauses_json)

        if risk_data:
            contract.risk_assessment = risk_data
            db.add(contract)

        await db.commit()

        return ExtractionResult(
            success=True,
            contract_id=contract.id,
            parties_count=len(parties_map),
            clauses_count=clauses_count,
            obligations_count=obligations_count,
            dates_count=dates_count,
            processing_time_ms=self._calc_time(start_time)
        )

    async def _quick_extraction(
        self,
        document_text: str,
        file_id: UUID,
        case_id: UUID,
        db: AsyncSession,
        start_time: datetime,
    ) -> ExtractionResult:
        """Perform quick single-prompt extraction."""
        try:
            # Use full extraction prompt for single LLM call
            prompt = EXTRACTION_PROMPTS["full_extraction"].format(
                document_text=document_text[:50000]  # Limit for quick extraction
            )

            response = await self.gemini.analyze(document_text[:50000], prompt)
            data = self._parse_json_response(response)

            if not data:
                return ExtractionResult(
                    success=False,
                    errors=["Failed to parse extraction response"],
                    processing_time_ms=self._calc_time(start_time)
                )

            # Create contract
            contract_data = data.get("contract", {})
            contract = Contract(
                case_id=case_id,
                file_id=file_id,
                title=contract_data.get("title", "Untitled Contract"),
                contract_type=self._parse_contract_type(contract_data.get("contract_type")),
                effective_date=self._parse_date(contract_data.get("effective_date")),
                expiration_date=self._parse_date(contract_data.get("expiration_date")),
                governing_law=contract_data.get("governing_law"),
                total_value=contract_data.get("total_value"),
                currency=contract_data.get("currency"),
                extracted_summary=contract_data.get("summary"),
                risk_assessment=data.get("risk_assessment"),
            )
            db.add(contract)
            await db.flush()

            # Create parties
            parties_map = {}
            for p_data in data.get("parties", []):
                party = Party(
                    case_id=case_id,
                    name=p_data.get("name", "Unknown"),
                    entity_type=self._parse_entity_type(p_data.get("entity_type")),
                    aliases=p_data.get("aliases"),
                )
                db.add(party)
                await db.flush()
                parties_map[p_data.get("name", "").lower()] = party

                contract_party = ContractParty(
                    contract_id=contract.id,
                    party_id=party.id,
                    role=self._parse_party_role(p_data.get("role")),
                )
                db.add(contract_party)

            # Create clauses
            clauses_count = 0
            for c_data in data.get("key_clauses", []):
                clause = Clause(
                    contract_id=contract.id,
                    category=self._parse_clause_category(c_data.get("category")),
                    section_reference=c_data.get("section_reference"),
                    text=c_data.get("text", ""),
                    risk_level=self._parse_risk_level(c_data.get("risk_level")),
                    plain_english=c_data.get("plain_english"),
                )
                db.add(clause)
                clauses_count += 1

            # Create obligations
            obligations_count = 0
            for o_data in data.get("obligations", []):
                obligation = Obligation(
                    contract_id=contract.id,
                    obligation_type=self._parse_obligation_type(o_data.get("type")),
                    description=o_data.get("description", ""),
                    obligor_party_id=self._find_party_id(o_data.get("obligor_name"), parties_map),
                    obligee_party_id=self._find_party_id(o_data.get("obligee_name"), parties_map),
                    due_date=self._parse_date(o_data.get("due_date")),
                )
                db.add(obligation)
                obligations_count += 1

            # Create dates
            dates_count = 0
            for d_data in data.get("key_dates", []):
                date_value = self._parse_date(d_data.get("date"))
                if date_value:
                    extracted_date = ExtractedDate(
                        case_id=case_id,
                        contract_id=contract.id,
                        date_value=date_value,
                        date_type=d_data.get("type", "other"),
                        description=d_data.get("description", ""),
                    )
                    db.add(extracted_date)
                    dates_count += 1

            await db.commit()

            return ExtractionResult(
                success=True,
                contract_id=contract.id,
                parties_count=len(parties_map),
                clauses_count=clauses_count,
                obligations_count=obligations_count,
                dates_count=dates_count,
                processing_time_ms=self._calc_time(start_time)
            )

        except Exception as e:
            logger.error(f"Quick extraction error: {e}")
            return ExtractionResult(
                success=False,
                errors=[str(e)],
                processing_time_ms=self._calc_time(start_time)
            )

    # ═══════════════════════════════════════════════════════════════════════════
    # INDIVIDUAL EXTRACTION METHODS
    # ═══════════════════════════════════════════════════════════════════════════

    async def _extract_contract_overview(self, document_text: str) -> Optional[dict]:
        """Extract contract overview information."""
        prompt = EXTRACTION_PROMPTS["contract_overview"].format(
            document_text=document_text
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def _extract_parties(self, document_text: str) -> Optional[dict]:
        """Extract parties from document."""
        prompt = EXTRACTION_PROMPTS["parties"].format(
            document_text=document_text
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def _extract_clauses(self, document_text: str) -> Optional[dict]:
        """Extract clauses from document."""
        prompt = EXTRACTION_PROMPTS["clauses"].format(
            document_text=document_text
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def _extract_obligations(
        self, document_text: str, parties_json: str
    ) -> Optional[dict]:
        """Extract obligations from document."""
        prompt = EXTRACTION_PROMPTS["obligations"].format(
            document_text=document_text,
            parties_json=parties_json,
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def _extract_dates(self, document_text: str) -> Optional[dict]:
        """Extract dates from document."""
        prompt = EXTRACTION_PROMPTS["dates"].format(
            document_text=document_text
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def _extract_risk_assessment(
        self, document_text: str, clauses_json: str, perspective: str = "the reviewing party"
    ) -> Optional[dict]:
        """Extract risk assessment."""
        prompt = EXTRACTION_PROMPTS["risk_assessment"].format(
            document_text=document_text,
            clauses_json=clauses_json,
            perspective=perspective,
        )
        response = await self.gemini.analyze(document_text, prompt)
        return self._parse_json_response(response)

    async def analyze_clause(
        self,
        clause_text: str,
        contract_type: str = "Unknown",
        parties: str = "Unknown",
        governing_law: str = "Unknown",
    ) -> Optional[dict]:
        """Analyze a specific clause in detail."""
        prompt = EXTRACTION_PROMPTS["clause_analysis"].format(
            clause_text=clause_text,
            contract_type=contract_type,
            parties=parties,
            governing_law=governing_law,
        )
        response = await self.gemini.analyze(clause_text, prompt)
        return self._parse_json_response(response)

    # ═══════════════════════════════════════════════════════════════════════════
    # HELPER METHODS
    # ═══════════════════════════════════════════════════════════════════════════

    async def _get_document_text(self, file_id: UUID, db: AsyncSession) -> str:
        """Get full document text from chunks."""
        result = await db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.file_id == file_id)
            .order_by(DocumentChunk.chunk_index)
        )
        chunks = result.scalars().all()

        return "\n\n".join(chunk.content for chunk in chunks)

    def _parse_json_response(self, response: str) -> Optional[dict]:
        """Parse JSON from LLM response, handling markdown code blocks."""
        if not response:
            return None

        # Try to find JSON in the response
        text = response.strip()

        # Remove markdown code blocks if present
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]

        if text.endswith("```"):
            text = text[:-3]

        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            # Try to find JSON object in text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
            return None

    def _parse_contract_type(self, value: Optional[str]) -> ContractType:
        """Parse contract type from string."""
        if not value:
            return ContractType.OTHER
        try:
            return ContractType(value.lower().replace(" ", "_"))
        except ValueError:
            return ContractType.OTHER

    def _parse_party_role(self, value: Optional[str]) -> PartyRole:
        """Parse party role from string."""
        if not value:
            return PartyRole.OTHER
        try:
            return PartyRole(value.lower().replace(" ", "_"))
        except ValueError:
            return PartyRole.OTHER

    def _parse_entity_type(self, value: Optional[str]) -> EntityType:
        """Parse entity type from string."""
        if not value:
            return EntityType.OTHER
        try:
            return EntityType(value.lower().replace(" ", "_"))
        except ValueError:
            return EntityType.OTHER

    def _parse_clause_category(self, value: Optional[str]) -> ClauseCategory:
        """Parse clause category from string."""
        if not value:
            return ClauseCategory.OTHER
        try:
            return ClauseCategory(value.lower().replace(" ", "_"))
        except ValueError:
            return ClauseCategory.OTHER

    def _parse_obligation_type(self, value: Optional[str]) -> ObligationType:
        """Parse obligation type from string."""
        if not value:
            return ObligationType.OTHER
        try:
            return ObligationType(value.lower().replace(" ", "_"))
        except ValueError:
            return ObligationType.OTHER

    def _parse_risk_level(self, value: Optional[str]) -> Optional[RiskLevel]:
        """Parse risk level from string."""
        if not value:
            return None
        try:
            return RiskLevel(value.lower())
        except ValueError:
            return None

    def _parse_date(self, value: Optional[str]) -> Optional[date]:
        """Parse date from string."""
        if not value:
            return None
        try:
            # Try ISO format first
            return date.fromisoformat(value)
        except ValueError:
            try:
                # Try datetime parsing
                dt = datetime.strptime(value, "%Y-%m-%d")
                return dt.date()
            except ValueError:
                return None

    def _find_party_id(
        self, name: Optional[str], parties_map: Dict[str, Party]
    ) -> Optional[UUID]:
        """Find party ID by name (case-insensitive)."""
        if not name:
            return None
        name_lower = name.lower()
        if name_lower in parties_map:
            return parties_map[name_lower].id
        # Try partial match
        for key, party in parties_map.items():
            if name_lower in key or key in name_lower:
                return party.id
        return None

    def _calc_time(self, start: datetime) -> int:
        """Calculate elapsed time in milliseconds."""
        return int((datetime.utcnow() - start).total_seconds() * 1000)
