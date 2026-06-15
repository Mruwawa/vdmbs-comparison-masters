"""Ground-truth construction for retrieval quality evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..logging import get_logger

logger = get_logger(__name__)


def build_geometric_ground_truth(
    query_embeddings: list[list[float]],
    document_embeddings: list[list[float]],
    document_ids: list[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Build ground truth by exhaustive cosine similarity (brute-force).

    Returns a list of dicts with keys ``query_id`` and ``relevant_ids``
    (ordered by descending similarity).
    """
    q = np.array(query_embeddings, dtype=np.float32)
    d = np.array(document_embeddings, dtype=np.float32)

    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-9)
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-9)

    sim = q @ d.T
    ground_truth: list[dict[str, Any]] = []
    for i, row in enumerate(sim):
        indices = np.argsort(-row)[:top_k]
        ground_truth.append(
            {
                "query_index": i,
                "relevant_ids": [document_ids[j] for j in indices],
            }
        )
    return ground_truth


def save_ground_truth(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write ground truth records to a JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Saved %d ground-truth records to %s", len(records), path)


def load_ground_truth(path: str | Path) -> list[dict[str, Any]]:
    """Load ground truth records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
