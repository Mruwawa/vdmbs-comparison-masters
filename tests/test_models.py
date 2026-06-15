"""Tests for DocumentRecord and QueryRecord Pydantic models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vectordb_benchmark.data.models import DocumentRecord, QueryRecord


def test_document_record_valid() -> None:
    rec = DocumentRecord(
        id=1,
        document_id="doc-001",
        text="Hello world",
        embedding=[0.1] * 768,
        metadata={"source": "manual"},
    )
    assert rec.id == 1
    assert len(rec.embedding) == 768
    assert rec.metadata["source"] == "manual"


def test_document_record_string_id() -> None:
    rec = DocumentRecord(
        id="abc-123",
        document_id="doc-002",
        text="Another doc",
        embedding=[0.0] * 10,
        metadata={},
    )
    assert rec.id == "abc-123"


def test_document_record_missing_required_field() -> None:
    with pytest.raises(ValidationError):
        DocumentRecord(
            id=1,
            text="Hello",
            embedding=[],
            metadata={},
        )


def test_document_record_empty_embedding_allowed() -> None:
    rec = DocumentRecord(id=2, document_id="d2", text="t", embedding=[], metadata={})
    assert rec.embedding == []


def test_query_record_valid() -> None:
    q = QueryRecord(id="q-1", question="What?", embedding=[0.5] * 768)
    assert q.filters is None


def test_query_record_with_filters() -> None:
    q = QueryRecord(
        id="q-2",
        question="How?",
        embedding=[0.1] * 768,
        filters={"source": "manual"},
    )
    assert q.filters == {"source": "manual"}


def test_query_record_missing_question() -> None:
    with pytest.raises(ValidationError):
        QueryRecord(id="q-3", embedding=[0.0])
