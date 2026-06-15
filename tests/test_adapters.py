"""Tests for adapter filter-mapping helpers and MockAdapter behaviour."""

from __future__ import annotations

import pytest

from vectordb_benchmark.data.models import DocumentRecord
from vectordb_benchmark.db.mock_adapter import MockAdapter




def test_mock_adapter_insert_and_search(mock_adapter: MockAdapter, sample_document: DocumentRecord) -> None:
    mock_adapter.insert_batch([sample_document])
    results = mock_adapter.search(sample_document.embedding, top_k=1)
    assert len(results) == 1
    r = results[0]
    assert r["id"] == str(sample_document.id)
    assert "score" in r
    assert "text" in r
    assert "metadata" in r


def test_mock_adapter_result_format(mock_adapter: MockAdapter, sample_document: DocumentRecord) -> None:
    mock_adapter.insert_batch([sample_document])
    results = mock_adapter.search(sample_document.embedding, top_k=1)
    assert set(results[0].keys()) >= {"id", "score", "text", "metadata"}


def test_mock_adapter_filter(mock_adapter: MockAdapter) -> None:
    doc_a = DocumentRecord(id=1, document_id="d1", text="A", embedding=[1.0, 0.0], metadata={"source": "manual"})
    doc_b = DocumentRecord(id=2, document_id="d2", text="B", embedding=[1.0, 0.0], metadata={"source": "auto"})
    mock_adapter.insert_batch([doc_a, doc_b])
    results = mock_adapter.search([1.0, 0.0], top_k=10, filters={"source": "manual"})
    ids = [r["id"] for r in results]
    assert "1" in ids
    assert "2" not in ids


def test_mock_adapter_no_filter_returns_all(mock_adapter: MockAdapter) -> None:
    for i in range(5):
        mock_adapter.insert_batch([
            DocumentRecord(id=i, document_id=f"d{i}", text=f"doc {i}", embedding=[1.0, 0.0], metadata={})
        ])
    results = mock_adapter.search([1.0, 0.0], top_k=10)
    assert len(results) == 5


def test_mock_adapter_reset(mock_adapter: MockAdapter, sample_document: DocumentRecord) -> None:
    mock_adapter.insert_batch([sample_document])
    mock_adapter.reset()
    mock_adapter.create_schema()
    results = mock_adapter.search(sample_document.embedding, top_k=5)
    assert len(results) == 0


def test_mock_adapter_top_k_respected(mock_adapter: MockAdapter) -> None:
    docs = [
        DocumentRecord(id=i, document_id=f"d{i}", text=f"doc {i}", embedding=[1.0, 0.0], metadata={})
        for i in range(10)
    ]
    mock_adapter.insert_batch(docs)
    results = mock_adapter.search([1.0, 0.0], top_k=3)
    assert len(results) == 3




def test_milvus_filter_expression_single() -> None:
    from vectordb_benchmark.db.milvus_adapter import MilvusAdapter

    adapter = MilvusAdapter(uri="http://localhost:19530", collection_name="test")
    expr = adapter._build_filter_expression({"source": "manual"})
    assert 'source == "manual"' in expr


def test_milvus_filter_expression_multi() -> None:
    from vectordb_benchmark.db.milvus_adapter import MilvusAdapter

    adapter = MilvusAdapter(uri="http://localhost:19530", collection_name="test")
    expr = adapter._build_filter_expression({"source": "manual", "language": "pl"})
    assert 'source == "manual"' in expr
    assert 'language == "pl"' in expr
    assert "&&" in expr


def test_milvus_filter_expression_empty() -> None:
    from vectordb_benchmark.db.milvus_adapter import MilvusAdapter

    adapter = MilvusAdapter(uri="http://localhost:19530", collection_name="test")
    assert adapter._build_filter_expression(None) == ""
    assert adapter._build_filter_expression({}) == ""




def test_qdrant_filter_none() -> None:
    from vectordb_benchmark.db.qdrant_adapter import QdrantAdapter

    adapter = QdrantAdapter(url="http://localhost:6333", collection_name="test")
    assert adapter._build_filter(None) is None
    assert adapter._build_filter({}) is None


def test_qdrant_filter_not_none() -> None:
    from vectordb_benchmark.db.qdrant_adapter import QdrantAdapter

    adapter = QdrantAdapter(url="http://localhost:6333", collection_name="test")
    f = adapter._build_filter({"source": "manual"})
    assert f is not None




def test_redis_knn_query_no_filter() -> None:
    from vectordb_benchmark.db.redis_adapter import RedisAdapter

    adapter = RedisAdapter(host="localhost", port=6379, index_name="idx:test", key_prefix="doc:")
    q = adapter._build_knn_query([0.1] * 768, top_k=5, filters=None)
    assert "[KNN 5 @embedding $vec AS score]" in q
    assert "@source" not in q


def test_redis_knn_query_with_filter() -> None:
    from vectordb_benchmark.db.redis_adapter import RedisAdapter

    adapter = RedisAdapter(host="localhost", port=6379, index_name="idx:test", key_prefix="doc:")
    q = adapter._build_knn_query([0.1] * 768, top_k=10, filters={"source": "manual"})
    assert "@source:{manual}" in q
    assert "[KNN 10 @embedding $vec AS score]" in q


def test_redis_vector_to_bytes() -> None:
    from vectordb_benchmark.db.redis_adapter import RedisAdapter
    import numpy as np

    vec = [0.1, 0.2, 0.3]
    b = RedisAdapter._vector_to_bytes(vec)
    recovered = np.frombuffer(b, dtype=np.float32).tolist()
    assert len(recovered) == 3
    assert abs(recovered[0] - 0.1) < 1e-6
