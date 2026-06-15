"""Tests for YAML config loading via Pydantic models."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from vectordb_benchmark.config import (
    load_databases_config,
    load_experiment_config,
    load_indexes_config,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(content), encoding="utf-8")
    return p


def test_load_experiment_config(tmp_path: Path) -> None:
    cfg_file = _write(
        tmp_path,
        "experiment.yaml",
        """\
        experiment:
          dataset_sizes: [1000]
          top_k: [5]
          concurrency: [1]
          warmup_queries: 10
          measurement_queries: 100
          repetitions: 3
          timeout_seconds: 30
          batch_size: 100
          random_seed: 42
        embedding:
          dimension: 512
          metric: cosine
          model_name: test-model
        filters:
          enabled: [false]
          default_field: source
          default_value: manual
          target_selectivity_range: [0.1, 0.3]
        paths:
          records: data/embeddings/documents.parquet
          queries: data/queries/queries.jsonl
          ground_truth_geometry: data/ground_truth/geometry.jsonl
          ground_truth_semantic: data/ground_truth/semantic.jsonl
          results_raw: results/raw
          results_aggregated: results/aggregated
        """,
    )
    cfg = load_experiment_config(cfg_file)
    assert cfg.dataset_sizes == [1000]
    assert cfg.top_k == [5]
    assert cfg.random_seed == 42
    assert cfg.embedding.dimension == 512
    assert cfg.embedding.model_name == "test-model"
    assert cfg.filters.default_field == "source"


def test_load_databases_config(tmp_path: Path) -> None:
    cfg_file = _write(
        tmp_path,
        "databases.yaml",
        """\
        milvus:
          uri: http://localhost:19530
          collection_name: documents
        qdrant:
          url: http://localhost:6333
          collection_name: documents
        redis:
          host: localhost
          port: 6379
          index_name: idx:documents
          key_prefix: "doc:"
        """,
    )
    cfg = load_databases_config(cfg_file)
    assert cfg.milvus.uri == "http://localhost:19530"
    assert cfg.qdrant.url == "http://localhost:6333"
    assert cfg.redis.port == 6379
    assert cfg.redis.key_prefix == "doc:"


def test_load_indexes_config(tmp_path: Path) -> None:
    cfg_file = _write(
        tmp_path,
        "indexes.yaml",
        """\
        common:
          metric: cosine
          vector_dim: 768
        milvus:
          index_type: HNSW
          params:
            M: 16
            efConstruction: 200
          search_params:
            ef: 64
        qdrant:
          hnsw_config:
            m: 16
            ef_construct: 200
          search_params:
            hnsw_ef: 64
        redis:
          index_type: HNSW
          params:
            M: 16
            EF_CONSTRUCTION: 200
            EF_RUNTIME: 64
            TYPE: FLOAT32
            DIM: 768
            DISTANCE_METRIC: COSINE
        """,
    )
    cfg = load_indexes_config(cfg_file)
    assert cfg.common.vector_dim == 768
    assert cfg.milvus.index_type == "HNSW"
    assert cfg.milvus.params["M"] == 16
    assert cfg.qdrant.hnsw_config.ef_construct == 200
    assert cfg.redis.params["DISTANCE_METRIC"] == "COSINE"
