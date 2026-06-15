"""Abstract base adapter and factory for vector databases."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..data.models import DocumentRecord


class VectorDbAdapter(ABC):
    """Common interface that every vector-database adapter must implement.

    All adapter implementations must honour the unified search result format::

        {
            "id":       str,
            "score":    float,
            "text":     str,
            "metadata": dict,
        }
    """

    name: str

    @abstractmethod
    def connect(self) -> None:
        """Open and authenticate a connection to the database."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all data (collection / index / keys) so the database is empty."""

    @abstractmethod
    def create_schema(self) -> None:
        """Create the collection / index schema (does not insert any data)."""

    @abstractmethod
    def insert_batch(self, records: list[DocumentRecord]) -> None:
        """Insert or upsert a batch of document records."""

    @abstractmethod
    def build_index(self) -> None:
        """Trigger index construction if it is not built automatically on insert."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to *top_k* nearest neighbours in unified result format."""

    @abstractmethod
    def close(self) -> None:
        """Release any held connections or resources."""

    def __enter__(self) -> "VectorDbAdapter":
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
