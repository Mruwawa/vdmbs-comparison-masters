"""Milvus vector database adapter."""

from __future__ import annotations

from typing import Any

from .base import VectorDbAdapter
from ..data.models import DocumentRecord
from ..logging import get_logger

logger = get_logger(__name__)


class MilvusAdapter(VectorDbAdapter):
    """Adapter for Milvus Standalone using *pymilvus*."""

    name = "milvus"

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "documents",
        index_config: dict[str, Any] | None = None,
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.index_config = index_config or {
            "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 200},
            "search_params": {"ef": 64},
        }
        self._client: Any = None

    def connect(self) -> None:
        """Connect to Milvus via pymilvus MilvusClient."""
        from pymilvus import MilvusClient

        self._client = MilvusClient(uri=self.uri)
        logger.info("Connected to Milvus at %s", self.uri)

    def reset(self) -> None:
        """Drop the collection if it exists."""
        if self._client.has_collection(self.collection_name):
            self._client.drop_collection(self.collection_name)
            logger.info("Dropped collection '%s'", self.collection_name)
        else:
            logger.debug("Collection '%s' did not exist, nothing to drop", self.collection_name)

    def create_schema(self) -> None:
        """Create the collection with explicit scalar fields plus a dynamic field slot."""
        from pymilvus import DataType, MilvusClient

        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=768)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65_535)
        schema.add_field(field_name="document_id", datatype=DataType.VARCHAR, max_length=500)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="language", datatype=DataType.VARCHAR, max_length=20)
        schema.add_field(field_name="document_type", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=1_000)
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=65_535)

        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
        )
        logger.info("Created Milvus collection '%s'", self.collection_name)

    def insert_batch(self, records: list[DocumentRecord]) -> None:
        """Insert a batch of DocumentRecords."""
        data = [
            {
                "id": (
                    rec.id
                    if isinstance(rec.id, int)
                    else abs(hash(str(rec.id))) % (2**63 - 1)
                ),
                "embedding": rec.embedding,
                "text": rec.text[:65_535],
                "document_id": rec.document_id[:500],
                "source": rec.metadata.get("source", "")[:100],
                "language": rec.metadata.get("language", "")[:20],
                "document_type": rec.metadata.get("document_type", "")[:100],
                "title": rec.metadata.get("title", "")[:1_000],
                "category": rec.metadata.get("category", "")[:2_000],
            }
            for rec in records
        ]
        self._client.insert(collection_name=self.collection_name, data=data)

    def build_index(self) -> None:
        """Create an HNSW index on the embedding field and load the collection."""
        from pymilvus import MilvusClient

        cfg = self.index_config
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=cfg.get("index_type", "HNSW"),
            metric_type="COSINE",
            params=cfg.get("params", {"M": 16, "efConstruction": 200}),
        )
        self._client.create_index(
            collection_name=self.collection_name,
            index_params=index_params,
        )
        self._client.load_collection(collection_name=self.collection_name)
        logger.info(
            "Built HNSW index and loaded collection '%s'", self.collection_name
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Vector search with optional metadata filter expressions."""
        ef = self.index_config.get("search_params", {}).get("ef", 64)
        filter_expr = self._build_filter_expression(filters)
        hits = self._client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            anns_field="embedding",
            limit=top_k,
            filter=filter_expr or "",
            search_params={"params": {"ef": ef}},
            output_fields=["text", "document_id", "source", "language", "document_type", "title", "category"],
        )[0]
        return [
            {
                "id": str(hit["id"]),
                "score": hit["distance"],
                "text": hit["entity"].get("text", ""),
                "metadata": {
                    k: hit["entity"].get(k, "")
                    for k in ("document_id", "source", "language", "document_type", "title", "category")
                },
            }
            for hit in hits
        ]

    def close(self) -> None:
        """Close the Milvus client connection."""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("Milvus client closed")

    def _build_filter_expression(self, filters: dict[str, Any] | None) -> str:
        """Map a plain dict of equality filters to a Milvus boolean expression.

        For 'category' (stored as CSV) uses ``like`` for substring matching.
        All other fields use exact ``==`` matching.

        Example::
            {"source": "manual"} → 'source == "manual"'
            {"category": "Historia"} → 'category like "%Historia%"'
        """
        if not filters:
            return ""
        parts: list[str] = []
        for key, value in filters.items():
            if isinstance(value, str):
                if key == "category":
                    parts.append(f'{key} like "%{value}%"')
                else:
                    parts.append(f'{key} == "{value}"')
            else:
                parts.append(f"{key} == {value}")
        return " && ".join(parts)
