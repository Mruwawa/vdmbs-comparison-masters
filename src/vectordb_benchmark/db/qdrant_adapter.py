"""Qdrant vector database adapter."""

from __future__ import annotations

from typing import Any

from .base import VectorDbAdapter
from ..data.models import DocumentRecord
from ..logging import get_logger

logger = get_logger(__name__)


class QdrantAdapter(VectorDbAdapter):
    """Adapter for Qdrant using *qdrant-client*."""

    name = "qdrant"

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "documents",
        index_config: dict[str, Any] | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.index_config = index_config or {
            "hnsw_config": {"m": 16, "ef_construct": 200},
            "search_params": {"hnsw_ef": 64},
        }
        self._client: Any = None

    def connect(self) -> None:
        """Instantiate QdrantClient."""
        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=self.url)
        logger.info("Connected to Qdrant at %s", self.url)

    def reset(self) -> None:
        """Delete the collection if it exists."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection_name in existing:
            self._client.delete_collection(self.collection_name)
            logger.info("Dropped collection '%s'", self.collection_name)
        else:
            logger.debug("Collection '%s' did not exist, nothing to drop", self.collection_name)

    def create_schema(self) -> None:
        """Create the collection with cosine distance VectorParams."""
        from qdrant_client.models import Distance, HnswConfigDiff, VectorParams

        hnsw = self.index_config.get("hnsw_config", {})
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(
                m=hnsw.get("m", 16),
                ef_construct=hnsw.get("ef_construct", 200),
            ),
        )
        logger.info("Created collection '%s'", self.collection_name)

    def insert_batch(self, records: list[DocumentRecord]) -> None:
        """Upsert a batch of PointStructs with full payload."""
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=(
                    rec.id
                    if isinstance(rec.id, int)
                    else abs(hash(str(rec.id))) % (2**31)
                ),
                vector=rec.embedding,
                payload={"text": rec.text, **rec.metadata},
            )
            for rec in records
        ]
        self._client.upsert(collection_name=self.collection_name, points=points)

    def build_index(self) -> None:
        """Qdrant builds the HNSW index automatically — log and return."""
        logger.info(
            "Qdrant: HNSW index is built automatically during insertion (collection '%s')",
            self.collection_name,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Vector search, converting results to the unified format."""
        from qdrant_client.models import SearchParams

        hnsw_ef = self.index_config.get("search_params", {}).get("hnsw_ef", 64)
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=self._build_filter(filters),
            limit=top_k,
            search_params=SearchParams(hnsw_ef=hnsw_ef),
            with_payload=True,
        )
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "text": r.payload.get("text", ""),
                "metadata": {k: v for k, v in r.payload.items() if k != "text"},
            }
            for r in response.points
        ]

    def close(self) -> None:
        """Close the Qdrant client."""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("Qdrant client closed")

    def _build_filter(self, filters: dict[str, Any] | None) -> Any:
        """Map equality filters to a qdrant_client.models.Filter object.

        Example::
            {"source": "manual"} → Filter(must=[FieldCondition(key="source", match=MatchValue(value="manual"))])
        """
        if not filters:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchText, MatchValue

        conditions = [
            FieldCondition(key=k, match=MatchText(text=v) if k == "category" else MatchValue(value=v))
            for k, v in filters.items()
        ]
        return Filter(must=conditions)
