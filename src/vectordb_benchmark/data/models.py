"""Shared data models used across the benchmark and RAG application."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class DocumentRecord(BaseModel):
    """A single document chunk with its embedding and metadata."""

    id: int | str
    document_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


class QueryRecord(BaseModel):
    """A single query with its embedding and optional metadata filters."""

    id: str
    question: str
    embedding: list[float]
    filters: dict[str, Any] | None = None


class SearchResult(BaseModel):
    """Unified search result format — database-agnostic."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any]
