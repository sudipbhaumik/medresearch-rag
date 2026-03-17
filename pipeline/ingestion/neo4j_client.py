"""Async Neo4j client for medresearch-rag.

Wraps the neo4j AsyncGraphDatabase driver. Use as an async context manager:

    async with Neo4jClient(settings) as client:
        await client.setup_schema()
        await client.upsert_node("Disease", "name", {"name": "diabetes"})
"""

from __future__ import annotations

from typing import Any

from neo4j import AsyncGraphDatabase, AsyncDriver

from config.neo4j_schema import CONSTRAINTS, INDEXES
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger

logger = get_logger(__name__)


class Neo4jClient:
    """Async Neo4j driver wrapper with convenience CRUD helpers."""

    def __init__(self, settings: Settings) -> None:
        self._uri: str = settings.neo4j_uri
        self._auth: tuple[str, str] = (settings.neo4j_user, settings.neo4j_password)
        self._driver: AsyncDriver | None = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "Neo4jClient":
        self._driver = AsyncGraphDatabase.driver(self._uri, auth=self._auth)
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None

    def _get_driver(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError("Neo4jClient must be used as an async context manager")
        return self._driver

    # ------------------------------------------------------------------
    # Core query
    # ------------------------------------------------------------------

    async def execute_query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict]:
        """Execute *cypher* and return all records as plain dicts."""
        async with self._get_driver().session() as session:
            result = await session.run(cypher, parameters=params or {})
            records = await result.data()
            return records

    # ------------------------------------------------------------------
    # Node helpers
    # ------------------------------------------------------------------

    async def upsert_node(
        self,
        label: str,
        match_key: str,
        properties: dict[str, Any],
    ) -> None:
        """MERGE on *match_key*, then set all *properties* on create and match."""
        match_val = properties[match_key]
        cypher = (
            f"MERGE (n:{label} {{{match_key}: $match_val}}) "
            "ON CREATE SET n += $props "
            "ON MATCH SET n += $props"
        )
        await self.execute_query(cypher, {"match_val": match_val, "props": properties})

    async def batch_upsert_nodes(
        self,
        label: str,
        records: list[dict[str, Any]],
        match_key: str,
    ) -> None:
        """Upsert a list of nodes in a single UNWIND Cypher call."""
        if not records:
            return
        cypher = (
            f"UNWIND $rows AS row "
            f"MERGE (n:{label} {{{match_key}: row.{match_key}}}) "
            "ON CREATE SET n += row "
            "ON MATCH SET n += row"
        )
        await self.execute_query(cypher, {"rows": records})

    # ------------------------------------------------------------------
    # Relationship helpers
    # ------------------------------------------------------------------

    async def upsert_relationship(
        self,
        from_label: str,
        from_key: str,
        from_val: Any,
        rel_type: str,
        to_label: str,
        to_key: str,
        to_val: Any,
        rel_props: dict[str, Any] | None = None,
    ) -> None:
        """MERGE the relationship between two nodes identified by their keys."""
        props_set = "SET r += $rel_props" if rel_props else ""
        cypher = (
            f"MATCH (a:{from_label} {{{from_key}: $from_val}}) "
            f"MATCH (b:{to_label} {{{to_key}: $to_val}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            f"{props_set}"
        )
        await self.execute_query(
            cypher,
            {"from_val": from_val, "to_val": to_val, "rel_props": rel_props or {}},
        )

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    async def setup_schema(self) -> None:
        """Apply all constraints and indexes from neo4j_schema.py."""
        for cypher in CONSTRAINTS + INDEXES:
            await self.execute_query(cypher)
        logger.info(
            f'{{"event":"neo4j_schema_setup","constraints":{len(CONSTRAINTS)},'
            f'"indexes":{len(INDEXES)},"correlation_id":"{get_correlation_id()}"}}'
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Return True if Neo4j is reachable."""
        try:
            result = await self.execute_query("RETURN 1 AS n")
            return bool(result and result[0].get("n") == 1)
        except Exception as exc:
            logger.warning(
                f'{{"event":"neo4j_health_check_failed","error":"{exc}",'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            return False
