"""
Cypher Query Builders - Pre-built queries for legal graph operations.

These queries leverage the graph structure to find relationships
between contracts, parties, clauses, and legal references.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from enum import Enum


class TraversalDirection(str, Enum):
    """Direction for graph traversal."""
    OUTGOING = "out"
    INCOMING = "in"
    BOTH = "both"


@dataclass
class QueryResult:
    """Structured query result."""
    cypher: str
    params: Dict[str, Any]
    return_columns: List[tuple]


class CypherQueryBuilder:
    """
    Builder for common Cypher queries on the legal graph.

    Graph Schema:
    - (Contract)-[:HAS_PARTY]->(Party)
    - (Contract)-[:CONTAINS_CLAUSE]->(Clause)
    - (Clause)-[:CREATES_OBLIGATION]->(Obligation)
    - (Contract)-[:GOVERNED_BY]->(Jurisdiction)
    - (Clause)-[:CITES]->(LegalReference)
    - (Contract)-[:RELATED_TO]->(Contract)
    """

    # ─────────────────────────────────────────────────────────────────────────
    # Party Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def find_party_contracts(party_name: str) -> QueryResult:
        """Find all contracts involving a party."""
        return QueryResult(
            cypher="""
                MATCH (p:Party {name: $party_name})<-[:HAS_PARTY]-(c:Contract)
                RETURN c, p.role as party_role
                ORDER BY c.effective_date DESC
            """,
            params={"party_name": party_name},
            return_columns=[("c", "agtype"), ("party_role", "agtype")]
        )

    @staticmethod
    def find_party_obligations(party_name: str) -> QueryResult:
        """Find all obligations for a specific party."""
        return QueryResult(
            cypher="""
                MATCH (p:Party {name: $party_name})<-[:HAS_PARTY]-(c:Contract)
                      -[:CONTAINS_CLAUSE]->(cl:Clause)
                      -[:CREATES_OBLIGATION]->(o:Obligation)
                WHERE o.obligor = $party_name OR o.obligee = $party_name
                RETURN c.title as contract, cl.section_ref as clause,
                       o.description as obligation, o.deadline as deadline,
                       CASE WHEN o.obligor = $party_name THEN 'obligor' ELSE 'obligee' END as role
            """,
            params={"party_name": party_name},
            return_columns=[
                ("contract", "agtype"),
                ("clause", "agtype"),
                ("obligation", "agtype"),
                ("deadline", "agtype"),
                ("role", "agtype")
            ]
        )

    @staticmethod
    def find_related_parties(party_name: str, max_depth: int = 2) -> QueryResult:
        """Find parties connected through shared contracts."""
        return QueryResult(
            cypher=f"""
                MATCH (p1:Party {{name: $party_name}})<-[:HAS_PARTY]-(c:Contract)
                      -[:HAS_PARTY]->(p2:Party)
                WHERE p1 <> p2
                RETURN DISTINCT p2.name as party, p2.entity_type as type,
                       collect(c.title) as shared_contracts
            """,
            params={"party_name": party_name},
            return_columns=[
                ("party", "agtype"),
                ("type", "agtype"),
                ("shared_contracts", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Contract Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def get_contract_graph(contract_id: str) -> QueryResult:
        """Get the full graph for a contract."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract {id: $contract_id})
                OPTIONAL MATCH (c)-[:HAS_PARTY]->(p:Party)
                OPTIONAL MATCH (c)-[:CONTAINS_CLAUSE]->(cl:Clause)
                OPTIONAL MATCH (cl)-[:CREATES_OBLIGATION]->(o:Obligation)
                OPTIONAL MATCH (c)-[:GOVERNED_BY]->(j:Jurisdiction)
                OPTIONAL MATCH (cl)-[:CITES]->(lr:LegalReference)
                RETURN c, collect(DISTINCT p) as parties,
                       collect(DISTINCT cl) as clauses,
                       collect(DISTINCT o) as obligations,
                       collect(DISTINCT j) as jurisdictions,
                       collect(DISTINCT lr) as legal_refs
            """,
            params={"contract_id": contract_id},
            return_columns=[
                ("c", "agtype"),
                ("parties", "agtype"),
                ("clauses", "agtype"),
                ("obligations", "agtype"),
                ("jurisdictions", "agtype"),
                ("legal_refs", "agtype")
            ]
        )

    @staticmethod
    def find_similar_contracts(contract_id: str) -> QueryResult:
        """Find contracts with similar parties, clauses, or references."""
        return QueryResult(
            cypher="""
                MATCH (c1:Contract {id: $contract_id})-[:HAS_PARTY]->(p:Party)
                      <-[:HAS_PARTY]-(c2:Contract)
                WHERE c1 <> c2
                WITH c2, count(p) as shared_parties

                OPTIONAL MATCH (c1)-[:CONTAINS_CLAUSE]->(cl1:Clause)
                               -[:CITES]->(lr:LegalReference)
                               <-[:CITES]-(cl2:Clause)
                               <-[:CONTAINS_CLAUSE]-(c2)

                RETURN c2.id as contract_id, c2.title as title,
                       c2.contract_type as type, shared_parties,
                       count(DISTINCT lr) as shared_references
                ORDER BY shared_parties DESC, shared_references DESC
                LIMIT 10
            """,
            params={"contract_id": contract_id},
            return_columns=[
                ("contract_id", "agtype"),
                ("title", "agtype"),
                ("type", "agtype"),
                ("shared_parties", "agtype"),
                ("shared_references", "agtype")
            ]
        )

    @staticmethod
    def find_contracts_by_clause_type(clause_category: str) -> QueryResult:
        """Find contracts containing a specific clause type."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract)-[:CONTAINS_CLAUSE]->(cl:Clause {category: $category})
                RETURN c.id as contract_id, c.title as title,
                       c.contract_type as type, cl.section_ref as section,
                       cl.risk_level as risk_level
                ORDER BY cl.risk_level DESC, c.effective_date DESC
            """,
            params={"category": clause_category},
            return_columns=[
                ("contract_id", "agtype"),
                ("title", "agtype"),
                ("type", "agtype"),
                ("section", "agtype"),
                ("risk_level", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Clause Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def find_high_risk_clauses(risk_level: str = "high") -> QueryResult:
        """Find high-risk clauses across all contracts."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract)-[:CONTAINS_CLAUSE]->(cl:Clause {risk_level: $risk_level})
                OPTIONAL MATCH (cl)-[:CREATES_OBLIGATION]->(o:Obligation)
                RETURN c.id as contract_id, c.title as contract_title,
                       cl.category as clause_type, cl.section_ref as section,
                       cl.summary as summary, collect(o.description) as obligations
                ORDER BY c.effective_date DESC
            """,
            params={"risk_level": risk_level},
            return_columns=[
                ("contract_id", "agtype"),
                ("contract_title", "agtype"),
                ("clause_type", "agtype"),
                ("section", "agtype"),
                ("summary", "agtype"),
                ("obligations", "agtype")
            ]
        )

    @staticmethod
    def compare_clause_patterns(clause_category: str) -> QueryResult:
        """Find patterns in how a clause type is used across contracts."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract)-[:CONTAINS_CLAUSE]->(cl:Clause {category: $category})
                WITH c.contract_type as contract_type, cl.risk_level as risk,
                     count(*) as count, collect(cl.summary)[0..3] as examples
                RETURN contract_type, risk, count, examples
                ORDER BY count DESC
            """,
            params={"category": clause_category},
            return_columns=[
                ("contract_type", "agtype"),
                ("risk", "agtype"),
                ("count", "agtype"),
                ("examples", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Obligation Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def find_upcoming_deadlines(days: int = 30) -> QueryResult:
        """Find obligations with deadlines in the next N days."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract)-[:CONTAINS_CLAUSE]->(cl:Clause)
                      -[:CREATES_OBLIGATION]->(o:Obligation)
                WHERE o.deadline IS NOT NULL
                  AND o.deadline >= date()
                  AND o.deadline <= date() + duration({days: $days})
                RETURN c.id as contract_id, c.title as contract,
                       o.obligor as responsible_party, o.description as obligation,
                       o.deadline as deadline, cl.category as clause_type
                ORDER BY o.deadline ASC
            """,
            params={"days": days},
            return_columns=[
                ("contract_id", "agtype"),
                ("contract", "agtype"),
                ("responsible_party", "agtype"),
                ("obligation", "agtype"),
                ("deadline", "agtype"),
                ("clause_type", "agtype")
            ]
        )

    @staticmethod
    def find_conditional_obligations(contract_id: str) -> QueryResult:
        """Find obligations with conditions/triggers."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract {id: $contract_id})-[:CONTAINS_CLAUSE]->(cl:Clause)
                      -[:CREATES_OBLIGATION]->(o:Obligation)
                WHERE o.condition IS NOT NULL AND o.condition <> ''
                RETURN cl.section_ref as section, o.obligor as obligor,
                       o.obligee as obligee, o.description as obligation,
                       o.condition as trigger_condition, o.deadline as deadline
            """,
            params={"contract_id": contract_id},
            return_columns=[
                ("section", "agtype"),
                ("obligor", "agtype"),
                ("obligee", "agtype"),
                ("obligation", "agtype"),
                ("trigger_condition", "agtype"),
                ("deadline", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Legal Reference Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def find_citation_usage(citation: str) -> QueryResult:
        """Find all uses of a legal citation."""
        return QueryResult(
            cypher="""
                MATCH (lr:LegalReference {citation: $citation})
                      <-[:CITES]-(cl:Clause)<-[:CONTAINS_CLAUSE]-(c:Contract)
                RETURN c.id as contract_id, c.title as contract,
                       cl.category as clause_type, cl.section_ref as section,
                       lr.source_type as source_type
            """,
            params={"citation": citation},
            return_columns=[
                ("contract_id", "agtype"),
                ("contract", "agtype"),
                ("clause_type", "agtype"),
                ("section", "agtype"),
                ("source_type", "agtype")
            ]
        )

    @staticmethod
    def find_jurisdiction_patterns(jurisdiction: str) -> QueryResult:
        """Find contracts governed by a jurisdiction and their patterns."""
        return QueryResult(
            cypher="""
                MATCH (c:Contract)-[:GOVERNED_BY]->(j:Jurisdiction {name: $jurisdiction})
                WITH c
                MATCH (c)-[:CONTAINS_CLAUSE]->(cl:Clause)
                WITH c.contract_type as contract_type,
                     collect(DISTINCT cl.category) as clause_types,
                     count(DISTINCT c) as contract_count
                RETURN contract_type, clause_types, contract_count
                ORDER BY contract_count DESC
            """,
            params={"jurisdiction": jurisdiction},
            return_columns=[
                ("contract_type", "agtype"),
                ("clause_types", "agtype"),
                ("contract_count", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Path Finding Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def find_connection_path(
        from_type: str,
        from_id: str,
        to_type: str,
        to_id: str,
        max_hops: int = 4
    ) -> QueryResult:
        """Find the shortest path between two entities."""
        return QueryResult(
            cypher=f"""
                MATCH path = shortestPath(
                    (a:{from_type} {{id: $from_id}})-[*1..{max_hops}]-(b:{to_type} {{id: $to_id}})
                )
                RETURN path, length(path) as hops
            """,
            params={"from_id": from_id, "to_id": to_id},
            return_columns=[("path", "agtype"), ("hops", "agtype")]
        )

    @staticmethod
    def find_common_connections(
        entity1_type: str,
        entity1_id: str,
        entity2_type: str,
        entity2_id: str
    ) -> QueryResult:
        """Find common connections between two entities."""
        return QueryResult(
            cypher=f"""
                MATCH (a:{entity1_type} {{id: $id1}})-[r1]-(common)-[r2]-(b:{entity2_type} {{id: $id2}})
                RETURN labels(common)[0] as connection_type,
                       common, type(r1) as rel1, type(r2) as rel2
            """,
            params={"id1": entity1_id, "id2": entity2_id},
            return_columns=[
                ("connection_type", "agtype"),
                ("common", "agtype"),
                ("rel1", "agtype"),
                ("rel2", "agtype")
            ]
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Aggregation Queries
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def get_clause_risk_summary() -> QueryResult:
        """Get summary of clause risks across all contracts."""
        return QueryResult(
            cypher="""
                MATCH (cl:Clause)
                WITH cl.category as category, cl.risk_level as risk, count(*) as count
                RETURN category, risk, count
                ORDER BY category,
                    CASE risk
                        WHEN 'critical' THEN 1
                        WHEN 'high' THEN 2
                        WHEN 'medium' THEN 3
                        WHEN 'low' THEN 4
                        ELSE 5
                    END
            """,
            params={},
            return_columns=[
                ("category", "agtype"),
                ("risk", "agtype"),
                ("count", "agtype")
            ]
        )

    @staticmethod
    def get_party_network_stats(party_name: str) -> QueryResult:
        """Get network statistics for a party."""
        return QueryResult(
            cypher="""
                MATCH (p:Party {name: $party_name})
                OPTIONAL MATCH (p)<-[:HAS_PARTY]-(c:Contract)
                OPTIONAL MATCH (c)-[:CONTAINS_CLAUSE]->(cl:Clause)
                OPTIONAL MATCH (cl)-[:CREATES_OBLIGATION]->(o:Obligation)
                WHERE o.obligor = $party_name
                WITH p, count(DISTINCT c) as contracts,
                     count(DISTINCT cl) as clauses,
                     count(DISTINCT o) as obligations_as_obligor

                OPTIONAL MATCH (p)<-[:HAS_PARTY]-(c2:Contract)-[:HAS_PARTY]->(p2:Party)
                WHERE p <> p2

                RETURN p.name as party, contracts, clauses, obligations_as_obligor,
                       count(DISTINCT p2) as connected_parties
            """,
            params={"party_name": party_name},
            return_columns=[
                ("party", "agtype"),
                ("contracts", "agtype"),
                ("clauses", "agtype"),
                ("obligations_as_obligor", "agtype"),
                ("connected_parties", "agtype")
            ]
        )
