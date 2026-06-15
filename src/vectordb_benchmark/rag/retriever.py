"""Retriever — embed a question and search the vector database."""

from __future__ import annotations

from typing import Any

from ..db.base import VectorDbAdapter
from ..data.embeddings import generate_embeddings
from ..logging import get_logger

logger = get_logger(__name__)


class Retriever:
    """Uses a VectorDbAdapter to find the most relevant document chunks for a query."""

    def __init__(
        self,
        adapter: VectorDbAdapter,
        top_k: int = 5,
        embedding_model: str = "PLACEHOLDER_EMBEDDING_MODEL",
        embedding_mode: str = "mock",
        embedding_dimension: int = 768,
    ) -> None:
        self.adapter = adapter
        self.top_k = top_k
        self.embedding_model = embedding_model
        self.embedding_mode = embedding_mode
        self.embedding_dimension = embedding_dimension

    def retrieve(
        self,
        question: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Embed *question* and return matching documents in unified format."""
        k = top_k if top_k is not None else self.top_k
        vectors = generate_embeddings(
            [question],
            model_name=self.embedding_model,
            mode=self.embedding_mode,
            dimension=self.embedding_dimension,
        )
        query_vector: list[float] = vectors[0]
        results = self.adapter.search(query_vector, top_k=k, filters=filters)
        logger.debug("retrieve: question=%r top_k=%d results=%d", question[:60], k, len(results))
        return results
