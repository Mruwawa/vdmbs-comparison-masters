"""Redis Vector Search adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import VectorDbAdapter
from ..data.models import DocumentRecord
from ..logging import get_logger

logger = get_logger(__name__)

_TAG_FIELDS = ("source", "language", "document_type", "category")


def _decode(value: bytes | str) -> str:
    """Safely decode a bytes value returned by redis-py (decode_responses=False)."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value) if value is not None else ""


class RedisAdapter(VectorDbAdapter):
    """Adapter for Redis Vector Search using *redis-py*.

    Data is stored as HASH entries under keys ``{key_prefix}{id}``.
    The vector is stored as raw bytes (numpy float32).
    The full-text / tag index is created via FT.CREATE.
    """

    name = "redis"

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        index_name: str = "idx:documents",
        key_prefix: str = "doc:",
        index_config: dict[str, Any] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.index_name = index_name
        self.key_prefix = key_prefix
        self.index_config = index_config or {
            "M": 16,
            "EF_CONSTRUCTION": 200,
            "EF_RUNTIME": 64,
            "TYPE": "FLOAT32",
            "DIM": 768,
            "DISTANCE_METRIC": "COSINE",
        }
        self._client: Any = None

    def connect(self) -> None:
        """Connect to Redis and verify that FT.CREATE is available."""
        import redis

        self._client = redis.Redis(
            host=self.host,
            port=self.port,
            decode_responses=False,
        )
        self._client.ping()
        self._check_ft_create_available()
        logger.info("Connected to Redis at %s:%d", self.host, self.port)

    def reset(self) -> None:
        """Drop the FT index and delete all keys with the configured prefix."""
        import redis.exceptions

        try:
            self._client.ft(self.index_name).dropindex(delete_documents=True)
            logger.info("Dropped index '%s' and associated keys", self.index_name)
        except redis.exceptions.ResponseError as exc:
            msg = str(exc).lower()
            if "unknown index name" in msg or "no such index" in msg:
                logger.debug("Index '%s' did not exist, nothing to drop", self.index_name)
            else:
                raise

    def create_schema(self) -> None:
        """Create the RediSearch index with TextField, TagFields, and VectorField."""
        from redis.commands.search.field import TagField, TextField, VectorField

        try:
            from redis.commands.search.indexDefinition import IndexDefinition, IndexType
        except ModuleNotFoundError:
            from redis.commands.search.index_definition import IndexDefinition, IndexType

        cfg = self.index_config
        schema = (
            TextField("text"),
            TagField("source"),
            TagField("language"),
            TagField("document_type"),
            TagField("category", separator="|"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": cfg.get("TYPE", "FLOAT32"),
                    "DIM": cfg.get("DIM", 768),
                    "DISTANCE_METRIC": cfg.get("DISTANCE_METRIC", "COSINE"),
                    "M": cfg.get("M", 16),
                    "EF_CONSTRUCTION": cfg.get("EF_CONSTRUCTION", 200),
                },
            ),
        )
        self._client.ft(self.index_name).create_index(
            schema,
            definition=IndexDefinition(
                prefix=[self.key_prefix],
                index_type=IndexType.HASH,
            ),
        )
        logger.info("Created RediSearch index '%s'", self.index_name)

    def insert_batch(self, records: list[DocumentRecord]) -> None:
        """Store each record as a HASH with the embedding as float32 bytes."""
        pipe = self._client.pipeline(transaction=False)
        for rec in records:
            key = f"{self.key_prefix}{rec.id}"
            pipe.hset(
                key,
                mapping={
                    b"text": rec.text.encode("utf-8"),
                    b"embedding": self._vector_to_bytes(rec.embedding),
                    b"source": rec.metadata.get("source", "").encode(),
                    b"language": rec.metadata.get("language", "").encode(),
                    b"document_type": rec.metadata.get("document_type", "").encode(),
                    b"title": rec.metadata.get("title", "").encode(),
                    b"document_id": rec.document_id.encode(),
                    b"category": rec.metadata.get("category", "").encode(),
                },
            )
        pipe.execute()

    def build_index(self) -> None:
        """Index is built lazily by Redis Search — log and return."""
        logger.info(
            "Redis: index '%s' is built lazily, no explicit build step required",
            self.index_name,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a KNN query via FT.SEARCH and return unified results."""
        from redis.commands.search.query import Query as RedisQuery

        query_str = self._build_knn_query(query_vector, top_k, filters)
        q = (
            RedisQuery(query_str)
            .return_fields(
                "text", "source", "language", "document_type", "title", "document_id", "category", "score"
            )
            .sort_by("score")
            .paging(0, top_k)
            .dialect(2)
        )
        raw = self._client.ft(self.index_name).search(
            q, query_params={"vec": self._vector_to_bytes(query_vector)}
        )
        results = []
        for doc in raw.docs:
            doc_id = doc.id
            if isinstance(doc_id, bytes):
                doc_id = doc_id.decode()
            if isinstance(doc_id, str) and ":" in doc_id:
                doc_id = doc_id.split(":", 1)[1]
            results.append(
                {
                    "id": str(doc_id),
                    "score": float(getattr(doc, "score", 0.0)),
                    "text": _decode(getattr(doc, "text", b"")),
                    "metadata": {
                        "source": _decode(getattr(doc, "source", b"")),
                        "language": _decode(getattr(doc, "language", b"")),
                        "document_type": _decode(getattr(doc, "document_type", b"")),
                        "title": _decode(getattr(doc, "title", b"")),
                        "document_id": _decode(getattr(doc, "document_id", b"")),
                        "category": _decode(getattr(doc, "category", b"")),
                    },
                }
            )
        return results

    def close(self) -> None:
        """Close the Redis connection pool."""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("Redis client closed")

    @staticmethod
    def _vector_to_bytes(vector: list[float]) -> bytes:
        """Encode a list of floats as little-endian float32 bytes."""
        return np.array(vector, dtype=np.float32).tobytes()

    def _build_knn_query(
        self,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> str:
        """Build the FT.SEARCH KNN query string.

        Without filters::
            [KNN 10 @embedding $vec AS score]

        With filters::
            (@source:{manual})=>[KNN 10 @embedding $vec AS score]
        """
        knn_part = f"[KNN {top_k} @embedding $vec AS score]"
        if not filters:
            return f"*=>{knn_part}"
        def _escape_tag(v: str) -> str:
            return v.replace(" ", "\\ ").replace(",", "\\,")
        tag_parts = " ".join(f"@{k}:{{{_escape_tag(v)}}}" for k, v in filters.items())
        return f"({tag_parts})=>{knn_part}"

    def _check_ft_create_available(self) -> None:
        """Raise RuntimeError if the connected Redis instance lacks FT.CREATE."""
        import redis.exceptions

        try:
            self._client.execute_command("FT.INFO", "__vectordb_probe__")
        except redis.exceptions.ResponseError:
            return
        except Exception as exc:
            raise RuntimeError(
                f"Redis FT (RediSearch) module unavailable — is Redis Stack running? ({exc})"
            ) from exc
