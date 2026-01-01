"""
Graph Sync - Synchronizes ontology entities to Apache AGE graph.

When entities are extracted and stored in the ontology tables,
this module syncs them to the graph for relationship queries.
"""

import logging
from typing import Optional, List, Dict, Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.services.graph.age_client import AGEClient, GraphConfig
from app.models.ontology import (
    Contract, Party, ContractParty, Clause, Obligation,
    LegalReference, ClauseLegalReference, ExtractedDate,
)

logger = logging.getLogger(__name__)


class GraphSync:
    """
    Synchronizes relational ontology data to the graph database.

    This enables graph traversal queries while keeping the source of
    truth in the relational tables.
    """

    def __init__(
        self,
        client: Optional[AGEClient] = None,
        config: Optional[GraphConfig] = None,
    ):
        """Initialize the graph sync service.

        Args:
            client: AGE client instance
            config: Graph configuration
        """
        self.client = client or AGEClient(config)

    async def sync_contract(
        self,
        contract_id: UUID,
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """
        Sync a contract and all its related entities to the graph.

        Args:
            contract_id: ID of the contract to sync
            db: Database session

        Returns:
            Summary of synced entities
        """
        stats = {
            "contract": False,
            "parties": 0,
            "clauses": 0,
            "obligations": 0,
            "legal_refs": 0,
            "relationships": 0,
        }

        try:
            # Get contract
            result = await db.execute(
                select(Contract).where(Contract.id == contract_id)
            )
            contract = result.scalar_one_or_none()

            if not contract:
                logger.warning(f"Contract {contract_id} not found")
                return stats

            # Sync contract node
            await self._sync_contract_node(contract, db)
            stats["contract"] = True

            # Sync parties
            stats["parties"] = await self._sync_parties(contract, db)

            # Sync clauses and their relationships
            clause_stats = await self._sync_clauses(contract, db)
            stats["clauses"] = clause_stats["clauses"]
            stats["obligations"] = clause_stats["obligations"]
            stats["legal_refs"] = clause_stats["legal_refs"]

            # Sync jurisdiction
            if contract.governing_law:
                await self._sync_jurisdiction(contract, db)
                stats["relationships"] += 1

            logger.info(f"Synced contract {contract_id} to graph: {stats}")
            return stats

        except Exception as e:
            logger.error(f"Error syncing contract {contract_id}: {e}")
            raise

    async def _sync_contract_node(
        self,
        contract: Contract,
        db: AsyncSession,
    ) -> None:
        """Create or update contract node in graph."""
        properties = {
            "id": str(contract.id),
            "file_id": str(contract.file_id) if contract.file_id else None,
            "title": contract.title,
            "contract_type": contract.contract_type.value if contract.contract_type else None,
            "effective_date": contract.effective_date.isoformat() if contract.effective_date else None,
            "termination_date": contract.termination_date.isoformat() if contract.termination_date else None,
            "governing_law": contract.governing_law,
            "status": contract.status,
        }

        # Check if exists
        existing = await self.client.find_node(
            db, "Contract", {"id": str(contract.id)}
        )

        if existing:
            # Update - delete and recreate (simple approach)
            await self.client.delete_node(db, "Contract", str(contract.id))

        await self.client.create_node(db, "Contract", properties)

    async def _sync_parties(
        self,
        contract: Contract,
        db: AsyncSession,
    ) -> int:
        """Sync all parties for a contract."""
        count = 0

        # Get party associations
        result = await db.execute(
            select(ContractParty, Party)
            .join(Party, ContractParty.party_id == Party.id)
            .where(ContractParty.contract_id == contract.id)
        )
        party_associations = result.all()

        for assoc, party in party_associations:
            # Create/update party node
            party_props = {
                "id": str(party.id),
                "name": party.name,
                "entity_type": party.entity_type.value if party.entity_type else None,
                "aliases": party.aliases,
            }

            existing = await self.client.find_node(
                db, "Party", {"id": str(party.id)}
            )
            if not existing:
                await self.client.create_node(db, "Party", party_props)

            # Create relationship
            edge_props = {
                "role": assoc.role.value if assoc.role else None,
                "is_primary": assoc.is_primary,
            }

            await self.client.create_edge(
                db,
                from_label="Contract",
                from_id=str(contract.id),
                to_label="Party",
                to_id=str(party.id),
                edge_type="HAS_PARTY",
                properties=edge_props,
            )
            count += 1

        return count

    async def _sync_clauses(
        self,
        contract: Contract,
        db: AsyncSession,
    ) -> Dict[str, int]:
        """Sync all clauses for a contract."""
        stats = {"clauses": 0, "obligations": 0, "legal_refs": 0}

        # Get clauses
        result = await db.execute(
            select(Clause).where(Clause.contract_id == contract.id)
        )
        clauses = result.scalars().all()

        for clause in clauses:
            # Create clause node
            clause_props = {
                "id": str(clause.id),
                "category": clause.category.value if clause.category else None,
                "section_ref": clause.section_ref,
                "summary": clause.summary,
                "risk_level": clause.risk_level.value if clause.risk_level else None,
                "page_start": clause.page_start,
                "page_end": clause.page_end,
            }

            await self.client.create_node(db, "Clause", clause_props)

            # Create contract->clause relationship
            await self.client.create_edge(
                db,
                from_label="Contract",
                from_id=str(contract.id),
                to_label="Clause",
                to_id=str(clause.id),
                edge_type="CONTAINS_CLAUSE",
            )
            stats["clauses"] += 1

            # Sync obligations for this clause
            stats["obligations"] += await self._sync_obligations(clause, db)

            # Sync legal references for this clause
            stats["legal_refs"] += await self._sync_clause_references(clause, db)

        return stats

    async def _sync_obligations(
        self,
        clause: Clause,
        db: AsyncSession,
    ) -> int:
        """Sync obligations for a clause."""
        count = 0

        result = await db.execute(
            select(Obligation).where(Obligation.clause_id == clause.id)
        )
        obligations = result.scalars().all()

        for obligation in obligations:
            # Create obligation node
            obligation_props = {
                "id": str(obligation.id),
                "obligation_type": obligation.obligation_type.value if obligation.obligation_type else None,
                "obligor": obligation.obligor,
                "obligee": obligation.obligee,
                "description": obligation.description,
                "condition": obligation.condition,
                "deadline": obligation.deadline.isoformat() if obligation.deadline else None,
                "is_recurring": obligation.is_recurring,
            }

            await self.client.create_node(db, "Obligation", obligation_props)

            # Create clause->obligation relationship
            await self.client.create_edge(
                db,
                from_label="Clause",
                from_id=str(clause.id),
                to_label="Obligation",
                to_id=str(obligation.id),
                edge_type="CREATES_OBLIGATION",
            )
            count += 1

        return count

    async def _sync_clause_references(
        self,
        clause: Clause,
        db: AsyncSession,
    ) -> int:
        """Sync legal references for a clause."""
        count = 0

        result = await db.execute(
            select(ClauseLegalReference, LegalReference)
            .join(LegalReference, ClauseLegalReference.legal_reference_id == LegalReference.id)
            .where(ClauseLegalReference.clause_id == clause.id)
        )
        ref_associations = result.all()

        for assoc, legal_ref in ref_associations:
            # Create/update legal reference node
            ref_props = {
                "id": str(legal_ref.id),
                "citation": legal_ref.citation,
                "title": legal_ref.title,
                "source_type": legal_ref.source_type.value if legal_ref.source_type else None,
                "jurisdiction": legal_ref.jurisdiction,
            }

            existing = await self.client.find_node(
                db, "LegalReference", {"id": str(legal_ref.id)}
            )
            if not existing:
                await self.client.create_node(db, "LegalReference", ref_props)

            # Create relationship
            await self.client.create_edge(
                db,
                from_label="Clause",
                from_id=str(clause.id),
                to_label="LegalReference",
                to_id=str(legal_ref.id),
                edge_type="CITES",
                properties={"context": assoc.context},
            )
            count += 1

        return count

    async def _sync_jurisdiction(
        self,
        contract: Contract,
        db: AsyncSession,
    ) -> None:
        """Sync jurisdiction for a contract."""
        if not contract.governing_law:
            return

        # Create jurisdiction node if doesn't exist
        existing = await self.client.find_node(
            db, "Jurisdiction", {"name": contract.governing_law}
        )

        if not existing:
            await self.client.create_node(
                db,
                "Jurisdiction",
                {"id": contract.governing_law, "name": contract.governing_law}
            )

        # Create relationship
        await self.client.create_edge(
            db,
            from_label="Contract",
            from_id=str(contract.id),
            to_label="Jurisdiction",
            to_id=contract.governing_law,
            edge_type="GOVERNED_BY",
        )

    async def sync_contract_relationships(
        self,
        contract_id: UUID,
        related_contract_ids: List[UUID],
        db: AsyncSession,
        relationship_type: str = "RELATED_TO",
    ) -> int:
        """
        Create relationships between contracts.

        Args:
            contract_id: Source contract
            related_contract_ids: Target contracts
            db: Database session
            relationship_type: Type of relationship

        Returns:
            Number of relationships created
        """
        count = 0

        for related_id in related_contract_ids:
            if related_id != contract_id:
                await self.client.create_edge(
                    db,
                    from_label="Contract",
                    from_id=str(contract_id),
                    to_label="Contract",
                    to_id=str(related_id),
                    edge_type=relationship_type,
                )
                count += 1

        return count

    async def delete_contract_graph(
        self,
        contract_id: UUID,
        db: AsyncSession,
    ) -> bool:
        """
        Delete a contract and all its graph relationships.

        Args:
            contract_id: Contract to delete
            db: Database session

        Returns:
            True if deleted
        """
        try:
            # Delete in order: obligations, clauses, then contract
            # Relationships are automatically deleted with DETACH DELETE

            # Get clauses first
            result = await db.execute(
                select(Clause).where(Clause.contract_id == contract_id)
            )
            clauses = result.scalars().all()

            # Delete obligations
            for clause in clauses:
                result = await db.execute(
                    select(Obligation).where(Obligation.clause_id == clause.id)
                )
                obligations = result.scalars().all()
                for obligation in obligations:
                    await self.client.delete_node(
                        db, "Obligation", str(obligation.id)
                    )

            # Delete clauses
            for clause in clauses:
                await self.client.delete_node(db, "Clause", str(clause.id))

            # Delete contract (DETACH will remove HAS_PARTY, GOVERNED_BY edges)
            await self.client.delete_node(db, "Contract", str(contract_id))

            logger.info(f"Deleted contract {contract_id} from graph")
            return True

        except Exception as e:
            logger.error(f"Error deleting contract graph: {e}")
            return False

    async def rebuild_full_graph(
        self,
        db: AsyncSession,
    ) -> Dict[str, int]:
        """
        Rebuild the entire graph from ontology tables.

        Warning: This clears and rebuilds everything.

        Args:
            db: Database session

        Returns:
            Statistics of rebuilt graph
        """
        total_stats = {
            "contracts": 0,
            "parties": 0,
            "clauses": 0,
            "obligations": 0,
            "legal_refs": 0,
        }

        # Get all contracts
        result = await db.execute(select(Contract))
        contracts = result.scalars().all()

        for contract in contracts:
            stats = await self.sync_contract(contract.id, db)
            total_stats["contracts"] += 1 if stats["contract"] else 0
            total_stats["parties"] += stats["parties"]
            total_stats["clauses"] += stats["clauses"]
            total_stats["obligations"] += stats["obligations"]
            total_stats["legal_refs"] += stats["legal_refs"]

        logger.info(f"Rebuilt full graph: {total_stats}")
        return total_stats
