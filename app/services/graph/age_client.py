"""
Apache AGE Client - PostgreSQL graph extension integration.

Apache AGE allows Cypher queries within PostgreSQL, keeping everything
in a single database (vectors, relational data, and graph).
"""

import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, AsyncConnection
from sqlalchemy import text

logger = logging.getLogger(__name__)


@dataclass
class GraphConfig:
    """Configuration for the graph database."""
    graph_name: str = "legal_graph"
    schema_name: str = "ag_catalog"


class AGEClient:
    """
    Client for Apache AGE graph operations.

    Apache AGE extends PostgreSQL with graph capabilities using Cypher.
    All graph data lives in the same Postgres instance as vectors and
    relational data.
    """

    def __init__(self, config: Optional[GraphConfig] = None):
        """Initialize the AGE client.

        Args:
            config: Graph configuration
        """
        self.config = config or GraphConfig()
        self._initialized = False

    async def initialize(self, db: AsyncSession) -> bool:
        """
        Initialize Apache AGE extension and create graph.

        Args:
            db: Database session

        Returns:
            True if initialization successful
        """
        try:
            # Check if AGE extension exists
            result = await db.execute(text(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'age')"
            ))
            age_exists = result.scalar()

            if not age_exists:
                # Create the extension
                await db.execute(text("CREATE EXTENSION IF NOT EXISTS age"))
                logger.info("Created Apache AGE extension")

            # Load AGE
            await db.execute(text("LOAD 'age'"))

            # Set search path to include ag_catalog
            await db.execute(text(
                f"SET search_path = {self.config.schema_name}, \"$user\", public"
            ))

            # Check if graph exists
            result = await db.execute(text(
                f"SELECT EXISTS(SELECT 1 FROM ag_catalog.ag_graph WHERE name = :name)"
            ), {"name": self.config.graph_name})
            graph_exists = result.scalar()

            if not graph_exists:
                # Create the graph
                await db.execute(text(
                    f"SELECT create_graph(:name)"
                ), {"name": self.config.graph_name})
                logger.info(f"Created graph: {self.config.graph_name}")

            await db.commit()
            self._initialized = True
            logger.info("Apache AGE initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize Apache AGE: {e}")
            return False

    async def _prepare_session(self, db: AsyncSession) -> None:
        """Prepare session for AGE queries."""
        await db.execute(text("LOAD 'age'"))
        await db.execute(text(
            f"SET search_path = {self.config.schema_name}, \"$user\", public"
        ))

    async def execute_cypher(
        self,
        db: AsyncSession,
        cypher: str,
        params: Optional[Dict[str, Any]] = None,
        return_columns: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query.

        Args:
            db: Database session
            cypher: Cypher query string
            params: Query parameters
            return_columns: List of (name, type) tuples for return columns

        Returns:
            List of result dictionaries
        """
        await self._prepare_session(db)

        # Build the return column specification
        if return_columns:
            columns = ", ".join(f"{name} agtype" for name, _ in return_columns)
        else:
            columns = "result agtype"

        # Escape single quotes in cypher for the wrapper
        escaped_cypher = cypher.replace("'", "''")

        # Build the full query
        # AGE uses a special wrapper function for Cypher
        if params:
            # Convert params to AGE format
            param_str = self._format_params(params)
            query = f"""
                SELECT * FROM cypher('{self.config.graph_name}', $$
                    {cypher}
                $$, {param_str}) as ({columns})
            """
        else:
            query = f"""
                SELECT * FROM cypher('{self.config.graph_name}', $$
                    {cypher}
                $$) as ({columns})
            """

        try:
            result = await db.execute(text(query))
            rows = result.fetchall()

            # Parse results
            results = []
            for row in rows:
                row_dict = {}
                for i, value in enumerate(row):
                    if return_columns and i < len(return_columns):
                        col_name = return_columns[i][0]
                    else:
                        col_name = f"col_{i}"
                    row_dict[col_name] = self._parse_agtype(value)
                results.append(row_dict)

            return results

        except Exception as e:
            logger.error(f"Cypher query failed: {e}\nQuery: {cypher}")
            raise

    def _format_params(self, params: Dict[str, Any]) -> str:
        """Format parameters for AGE query."""
        import json
        return f"'{json.dumps(params)}'::agtype"

    def _parse_agtype(self, value: Any) -> Any:
        """Parse AGE agtype value to Python type."""
        if value is None:
            return None

        # agtype values come as strings, parse them
        if isinstance(value, str):
            import json
            try:
                # AGE returns JSON-like strings
                return json.loads(value)
            except json.JSONDecodeError:
                return value

        return value

    async def create_node(
        self,
        db: AsyncSession,
        label: str,
        properties: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Create a node in the graph.

        Args:
            db: Database session
            label: Node label (e.g., 'Contract', 'Party')
            properties: Node properties

        Returns:
            Created node data
        """
        import json
        props_str = json.dumps(properties)

        cypher = f"""
            CREATE (n:{label} $props)
            RETURN n
        """

        results = await self.execute_cypher(
            db,
            cypher,
            params={"props": properties},
            return_columns=[("n", "agtype")]
        )

        return results[0] if results else {}

    async def create_edge(
        self,
        db: AsyncSession,
        from_label: str,
        from_id: str,
        to_label: str,
        to_id: str,
        edge_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create an edge between nodes.

        Args:
            db: Database session
            from_label: Source node label
            from_id: Source node ID
            to_label: Target node label
            to_id: Target node ID
            edge_type: Relationship type (e.g., 'HAS_PARTY')
            properties: Edge properties

        Returns:
            Created edge data
        """
        props = properties or {}

        cypher = f"""
            MATCH (a:{from_label} {{id: $from_id}})
            MATCH (b:{to_label} {{id: $to_id}})
            CREATE (a)-[r:{edge_type} $props]->(b)
            RETURN r
        """

        results = await self.execute_cypher(
            db,
            cypher,
            params={"from_id": from_id, "to_id": to_id, "props": props},
            return_columns=[("r", "agtype")]
        )

        return results[0] if results else {}

    async def find_node(
        self,
        db: AsyncSession,
        label: str,
        properties: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Find a node by label and properties.

        Args:
            db: Database session
            label: Node label
            properties: Properties to match

        Returns:
            Node data or None
        """
        # Build property match string
        prop_matches = " AND ".join(f"n.{k} = ${k}" for k in properties.keys())

        cypher = f"""
            MATCH (n:{label})
            WHERE {prop_matches}
            RETURN n
            LIMIT 1
        """

        results = await self.execute_cypher(
            db,
            cypher,
            params=properties,
            return_columns=[("n", "agtype")]
        )

        return results[0] if results else None

    async def find_connected(
        self,
        db: AsyncSession,
        label: str,
        node_id: str,
        edge_type: Optional[str] = None,
        direction: str = "both",
        target_label: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Find nodes connected to a given node.

        Args:
            db: Database session
            label: Source node label
            node_id: Source node ID
            edge_type: Optional edge type filter
            direction: 'in', 'out', or 'both'
            target_label: Optional target node label filter

        Returns:
            List of connected nodes with edge info
        """
        # Build edge pattern
        edge_pattern = f":{edge_type}" if edge_type else ""
        target_pattern = f":{target_label}" if target_label else ""

        if direction == "out":
            pattern = f"-[r{edge_pattern}]->(m{target_pattern})"
        elif direction == "in":
            pattern = f"<-[r{edge_pattern}]-(m{target_pattern})"
        else:
            pattern = f"-[r{edge_pattern}]-(m{target_pattern})"

        cypher = f"""
            MATCH (n:{label} {{id: $node_id}}){pattern}
            RETURN m, type(r) as rel_type, r
        """

        results = await self.execute_cypher(
            db,
            cypher,
            params={"node_id": node_id},
            return_columns=[("m", "agtype"), ("rel_type", "agtype"), ("r", "agtype")]
        )

        return results

    async def delete_node(
        self,
        db: AsyncSession,
        label: str,
        node_id: str,
        detach: bool = True,
    ) -> bool:
        """
        Delete a node from the graph.

        Args:
            db: Database session
            label: Node label
            node_id: Node ID
            detach: Whether to delete connected edges too

        Returns:
            True if deleted
        """
        detach_keyword = "DETACH " if detach else ""

        cypher = f"""
            MATCH (n:{label} {{id: $node_id}})
            {detach_keyword}DELETE n
        """

        await self.execute_cypher(
            db,
            cypher,
            params={"node_id": node_id},
        )

        return True

    async def get_graph_stats(self, db: AsyncSession) -> Dict[str, Any]:
        """
        Get statistics about the graph.

        Args:
            db: Database session

        Returns:
            Dictionary with node and edge counts by type
        """
        # Count nodes by label
        node_counts = {}
        labels = ["Contract", "Party", "Clause", "Obligation", "LegalReference", "Jurisdiction"]

        for label in labels:
            try:
                cypher = f"""
                    MATCH (n:{label})
                    RETURN count(n) as count
                """
                results = await self.execute_cypher(
                    db,
                    cypher,
                    return_columns=[("count", "agtype")]
                )
                node_counts[label] = results[0].get("count", 0) if results else 0
            except Exception:
                node_counts[label] = 0

        # Count edges
        edge_types = ["HAS_PARTY", "CONTAINS_CLAUSE", "CREATES_OBLIGATION",
                      "GOVERNED_BY", "CITES", "RELATED_TO"]
        edge_counts = {}

        for edge_type in edge_types:
            try:
                cypher = f"""
                    MATCH ()-[r:{edge_type}]->()
                    RETURN count(r) as count
                """
                results = await self.execute_cypher(
                    db,
                    cypher,
                    return_columns=[("count", "agtype")]
                )
                edge_counts[edge_type] = results[0].get("count", 0) if results else 0
            except Exception:
                edge_counts[edge_type] = 0

        return {
            "nodes": node_counts,
            "edges": edge_counts,
            "total_nodes": sum(node_counts.values()),
            "total_edges": sum(edge_counts.values()),
        }
