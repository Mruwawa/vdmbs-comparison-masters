"""Pydantic configuration models and YAML loaders for the benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field




class EmbeddingConfig(BaseModel):
    dimension: int = 768
    metric: str = "cosine"
    model_name: str = "PLACEHOLDER_EMBEDDING_MODEL"


class FiltersConfig(BaseModel):
    enabled: list[bool] = [False, True]
    default_field: str = "source"
    default_value: str = "manual"
    target_selectivity_range: list[float] = [0.10, 0.30]


class PathsConfig(BaseModel):
    records: str = "data/embeddings/documents.parquet"
    queries: str = "data/queries/queries.jsonl"
    ground_truth_geometry: str = "data/ground_truth/geometry.jsonl"
    ground_truth_semantic: str = "data/ground_truth/semantic.jsonl"
    results_raw: str = "results/raw"
    results_aggregated: str = "results/aggregated"


class ExperimentConfig(BaseModel):
    dataset_sizes: list[int] = [10000, 100000]
    top_k: list[int] = [5, 10, 20]
    concurrency: list[int] = [1, 10, 50]
    warmup_queries: int = 200
    measurement_queries: int = 1000
    repetitions: int = 5
    timeout_seconds: int = 30
    batch_size: int = 1000
    random_seed: int = 42
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)




class MilvusDbConfig(BaseModel):
    uri: str = "http://localhost:19530"
    collection_name: str = "documents"


class QdrantDbConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection_name: str = "documents"


class RedisDbConfig(BaseModel):
    host: str = "localhost"
    port: int = 6379
    index_name: str = "idx:documents"
    key_prefix: str = "doc:"


class DatabasesConfig(BaseModel):
    milvus: MilvusDbConfig = Field(default_factory=MilvusDbConfig)
    qdrant: QdrantDbConfig = Field(default_factory=QdrantDbConfig)
    redis: RedisDbConfig = Field(default_factory=RedisDbConfig)




class CommonIndexConfig(BaseModel):
    metric: str = "cosine"
    vector_dim: int = 768


class MilvusIndexConfig(BaseModel):
    index_type: str = "HNSW"
    params: dict[str, Any] = Field(default_factory=lambda: {"M": 16, "efConstruction": 200})
    search_params: dict[str, Any] = Field(default_factory=lambda: {"ef": 64})


class QdrantHnswConfig(BaseModel):
    m: int = 16
    ef_construct: int = 200


class QdrantIndexConfig(BaseModel):
    hnsw_config: QdrantHnswConfig = Field(default_factory=QdrantHnswConfig)
    search_params: dict[str, Any] = Field(default_factory=lambda: {"hnsw_ef": 64})


class RedisIndexConfig(BaseModel):
    index_type: str = "HNSW"
    params: dict[str, Any] = Field(
        default_factory=lambda: {
            "M": 16,
            "EF_CONSTRUCTION": 200,
            "EF_RUNTIME": 64,
            "TYPE": "FLOAT32",
            "DIM": 768,
            "DISTANCE_METRIC": "COSINE",
        }
    )


class IndexesConfig(BaseModel):
    common: CommonIndexConfig = Field(default_factory=CommonIndexConfig)
    milvus: MilvusIndexConfig = Field(default_factory=MilvusIndexConfig)
    qdrant: QdrantIndexConfig = Field(default_factory=QdrantIndexConfig)
    redis: RedisIndexConfig = Field(default_factory=RedisIndexConfig)




class RagLlmConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024


class RagEvalConfig(BaseModel):
    repetitions: int = 3
    top_k_values: list[int] = [5, 10]
    sample_queries: int = 50


class RagConfig(BaseModel):
    judge_llm: RagLlmConfig = Field(default_factory=RagLlmConfig)
    eval: RagEvalConfig = Field(default_factory=RagEvalConfig)
    retriever: dict[str, Any] = Field(default_factory=lambda: {"top_k": 5})




def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_experiment_config(path: str | Path = "config/experiment.yaml") -> ExperimentConfig:
    raw = _load_yaml(path)
    data: dict[str, Any] = {}
    if "experiment" in raw:
        data.update(raw["experiment"])
    for key in ("embedding", "filters", "paths"):
        if key in raw:
            data[key] = raw[key]
    return ExperimentConfig.model_validate(data)


def load_databases_config(path: str | Path = "config/databases.yaml") -> DatabasesConfig:
    return DatabasesConfig.model_validate(_load_yaml(path))


def load_indexes_config(path: str | Path = "config/indexes.yaml") -> IndexesConfig:
    return IndexesConfig.model_validate(_load_yaml(path))


def load_rag_config(path: str | Path = "config/rag.yaml") -> RagConfig:
    return RagConfig.model_validate(_load_yaml(path))
