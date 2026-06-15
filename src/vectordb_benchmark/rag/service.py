"""RAG service — ties together Retriever + Generator for the FastAPI backend."""

from __future__ import annotations

from typing import Any

from .retriever import Retriever
from .generator import Generator
from ..logging import get_logger

logger = get_logger(__name__)


class RagService:
    """High-level service that handles /search and /ask requests."""

    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    def search(
        self,
        question: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return retrieved chunks without generating an answer."""
        return self.retriever.retrieve(question, filters=filters, top_k=top_k)

    def ask(
        self,
        question: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve chunks, generate an answer, and return both.

        Returns
        -------
        Dict with keys: ``answer`` (str), ``context`` (list of result dicts).
        """
        chunks = self.retriever.retrieve(question, filters=filters, top_k=top_k)
        answer = self.generator.generate(question, chunks)
        return {"answer": answer, "context": chunks}
