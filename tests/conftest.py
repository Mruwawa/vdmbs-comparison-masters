"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from vectordb_benchmark.data.models import DocumentRecord, QueryRecord
from vectordb_benchmark.db.mock_adapter import MockAdapter


@pytest.fixture()
def sample_document() -> DocumentRecord:
    return DocumentRecord(
        id=1,
        document_id="doc-001",
        text="This is a sample document for testing the benchmark pipeline.",
        embedding=[0.1] * 768,
        metadata={
            "source": "manual",
            "language": "pl",
            "document_type": "article",
            "section": "intro",
        },
    )


@pytest.fixture()
def sample_query() -> QueryRecord:
    return QueryRecord(
        id="q-001",
        question="What is this document about?",
        embedding=[0.1] * 768,
        filters={"source": "manual"},
    )


@pytest.fixture()
def mock_adapter() -> MockAdapter:
    adapter = MockAdapter()
    adapter.connect()
    adapter.reset()
    adapter.create_schema()
    return adapter
