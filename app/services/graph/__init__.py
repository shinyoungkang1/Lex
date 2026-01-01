"""
Graph Service - Apache AGE knowledge graph for legal entity relationships.

Uses PostgreSQL's Apache AGE extension for graph queries within the same database.
"""

from app.services.graph.age_client import AGEClient, GraphConfig
from app.services.graph.queries import CypherQueryBuilder
from app.services.graph.sync import GraphSync
from app.services.graph.retriever import GraphRetriever

__all__ = [
    "AGEClient",
    "GraphConfig",
    "CypherQueryBuilder",
    "GraphSync",
    "GraphRetriever",
]
