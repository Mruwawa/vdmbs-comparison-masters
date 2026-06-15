"""Loaders for processed data files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .models import DocumentRecord, QueryRecord
from ..logging import get_logger

logger = get_logger(__name__)


def load_embeddings(path: str | Path, limit: int | None = None) -> list[DocumentRecord]:
    """Load DocumentRecords from a Parquet file written by generate_embeddings.py."""
    df = pd.read_parquet(path)
    if limit is not None:
        df = df.head(limit)
    records: list[DocumentRecord] = []
    for _, row in df.iterrows():
        records.append(
            DocumentRecord(
                id=row["id"],
                document_id=row["document_id"],
                text=row["text"],
                embedding=list(row["embedding"]),
                metadata={k: row[k] for k in row.index if k not in ("id", "document_id", "text", "embedding")},
            )
        )
    logger.info("Loaded %d records from %s", len(records), path)
    return records


def load_queries(path: str | Path) -> list[QueryRecord]:
    """Load QueryRecords from a JSONL file."""
    import json

    queries: list[QueryRecord] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                queries.append(QueryRecord.model_validate(json.loads(line)))
    logger.info("Loaded %d queries from %s", len(queries), path)
    return queries


def load_chunks(path: str | Path) -> list[dict]:
    """Load raw text chunks from a JSONL file."""
    import json

    chunks: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    logger.info("Loaded %d chunks from %s", len(chunks), path)
    return chunks
