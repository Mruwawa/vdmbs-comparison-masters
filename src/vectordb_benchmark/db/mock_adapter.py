"""In-memory mock adapter — used for unit tests and infrastructure validation."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import VectorDbAdapter
from ..data.models import DocumentRecord
from ..logging import get_logger

logger = get_logger(__name__)


class MockAdapter(VectorDbAdapter):
    """Fully functional in-memory adapter backed by a Python list.

    Implements exact cosine similarity search.  Use this adapter to validate
    the benchmark pipeline without running any database containers.
    """

    name = "mock"

    def __init__(self) -> None:
        self._records: list[DocumentRecord] = []
        self._connected = False

    def connect(self) -> None:
        self._connected = True
        logger.debug("MockAdapter connected")

    def reset(self) -> None:
        self._records = []
        logger.debug("MockAdapter reset")

    def create_schema(self) -> None:
        pass

    def insert_batch(self, records: list[DocumentRecord]) -> None:
        self._records.extend(records)
        logger.debug("MockAdapter inserted %d records (total: %d)", len(records), len(self._records))

    def build_index(self) -> None:
        pass

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k results by cosine similarity, with optional equality filtering."""
        q = np.array(query_vector, dtype=np.float32)
        norm_q = np.linalg.norm(q)
        if norm_q == 0:
            norm_q = 1.0

        candidates = self._records
        if filters:
            candidates = [
                r for r in candidates
                if all(r.metadata.get(k) == v for k, v in filters.items())
            ]

        scored: list[tuple[float, DocumentRecord]] = []
        for rec in candidates:
            v = np.array(rec.embedding, dtype=np.float32)
            norm_v = np.linalg.norm(v)
            if norm_v == 0:
                score = 0.0
            else:
                score = float(np.dot(q, v) / (norm_q * norm_v))
            scored.append((score, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": str(rec.id),
                "score": score,
                "text": rec.text,
                "metadata": rec.metadata,
            }
            for score, rec in scored[:top_k]
        ]

    def close(self) -> None:
        self._connected = False
        logger.debug("MockAdapter closed")
