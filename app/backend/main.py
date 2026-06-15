"""FastAPI backend for the RAG demonstration application."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vectordb_benchmark.config import load_databases_config, load_experiment_config, load_rag_config
from vectordb_benchmark.db import get_adapter
from vectordb_benchmark.rag.retriever import Retriever
from vectordb_benchmark.rag.generator import Generator
from vectordb_benchmark.rag.service import RagService


app = FastAPI(
    title="VectorDB Benchmark RAG API",
    version="0.1.0",
    description="Compare Milvus, Qdrant and Redis Vector Search via a unified RAG interface.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



class SearchRequest(BaseModel):
    database: str
    question: str
    top_k: int = 5
    filters: dict[str, str] | None = None


class SearchResultItem(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    database: str
    question: str
    elapsed_ms: float
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    database: str
    question: str
    top_k: int = 5
    filters: dict[str, str] | None = None


class ContextItem(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]


class AskResponse(BaseModel):
    database: str
    answer: str
    elapsed_ms: float
    context: list[ContextItem]



_VALID_DBS = {"milvus", "qdrant", "redis", "mock"}
_db_cfg = None
_exp_cfg = None
_rag_cfg = None


def _get_service(database: str) -> RagService:
    global _db_cfg, _exp_cfg, _rag_cfg
    if database not in _VALID_DBS:
        raise HTTPException(status_code=400, detail=f"Unknown database: {database!r}")
    if _db_cfg is None:
        _db_cfg = load_databases_config()
        _exp_cfg = load_experiment_config()
        _rag_cfg = load_rag_config()

    adapter = get_adapter(database, _db_cfg)
    adapter.connect()
    retriever = Retriever(
        adapter=adapter,
        top_k=5,
        embedding_model=_exp_cfg.embedding.model_name,
        embedding_mode=os.getenv("EMBEDDING_MODE", "mock"),
        embedding_dimension=_exp_cfg.embedding.dimension,
    )
    generator = Generator(
        model=_rag_cfg.judge_llm.model,
        temperature=_rag_cfg.judge_llm.temperature,
        max_tokens=_rag_cfg.judge_llm.max_tokens,
    )
    return RagService(retriever=retriever, generator=generator)




@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest) -> SearchResponse:
    service = _get_service(req.database)
    t0 = time.perf_counter()
    results = service.search(req.question, filters=req.filters, top_k=req.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return SearchResponse(
        database=req.database,
        question=req.question,
        elapsed_ms=round(elapsed_ms, 2),
        results=[SearchResultItem(**r) for r in results],
    )


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    service = _get_service(req.database)
    t0 = time.perf_counter()
    result = service.ask(req.question, filters=req.filters, top_k=req.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return AskResponse(
        database=req.database,
        answer=result["answer"],
        elapsed_ms=round(elapsed_ms, 2),
        context=[ContextItem(id=c["id"], text=c["text"], metadata=c["metadata"]) for c in result["context"]],
    )



if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
