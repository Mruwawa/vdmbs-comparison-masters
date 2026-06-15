"""Database adapter sub-package and factory."""

from __future__ import annotations

from .base import VectorDbAdapter
from .mock_adapter import MockAdapter


def get_adapter(name: str, config: object | None = None) -> VectorDbAdapter:
    """Return a configured adapter instance for the requested database.

    Parameters
    ----------
    name:   One of ``"milvus"``, ``"qdrant"``, ``"redis"``, ``"mock"``.
    config: A :class:`~vectordb_benchmark.config.DatabasesConfig` instance
            (required for all real databases).
    """
    name = name.lower()

    if name == "mock":
        return MockAdapter()

    if config is None:
        raise ValueError(f"config is required for adapter '{name}'")

    if name == "qdrant":
        from .qdrant_adapter import QdrantAdapter

        return QdrantAdapter(
            url=config.qdrant.url,
            collection_name=config.qdrant.collection_name,
        )

    if name == "milvus":
        from .milvus_adapter import MilvusAdapter

        return MilvusAdapter(
            uri=config.milvus.uri,
            collection_name=config.milvus.collection_name,
        )

    if name == "redis":
        from .redis_adapter import RedisAdapter

        return RedisAdapter(
            host=config.redis.host,
            port=config.redis.port,
            index_name=config.redis.index_name,
            key_prefix=config.redis.key_prefix,
        )

    raise ValueError(
        f"Unknown database: {name!r}. Choose from: milvus, qdrant, redis, mock"
    )


__all__ = ["VectorDbAdapter", "MockAdapter", "get_adapter"]
