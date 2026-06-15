"""LLM-as-a-Judge evaluation for RAG quality.

Evaluates a representative subset of queries using the LLM judge.

Usage
-----
  python scripts/run_rag_eval.py --db qdrant --size 10000 --top-k 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_dotenv = _ROOT / ".env"
if _dotenv.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_dotenv)
    except ModuleNotFoundError:
        for _line in _dotenv.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _, _v = _line.partition("=")
                os.environ.setdefault(_k.strip(), _v.strip())

sys.path.insert(0, str(_ROOT / "src"))

from vectordb_benchmark.config import (
    load_databases_config,
    load_experiment_config,
    load_rag_config,
)
from vectordb_benchmark.data.loader import load_queries
from vectordb_benchmark.db import get_adapter
from vectordb_benchmark.eval.llm_judge import LLMJudge
from vectordb_benchmark.rag.retriever import Retriever
from vectordb_benchmark.rag.generator import Generator
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge RAG evaluation")
    parser.add_argument("--db", required=True, choices=["milvus", "qdrant", "redis", "mock"])
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--databases-config", default="config/databases.yaml")
    parser.add_argument("--rag-config", default="config/rag.yaml")
    parser.add_argument("--output", default="results/aggregated/rag_eval.jsonl")
    parser.add_argument(
        "--queries",
        default=None,
        help="Path to queries JSONL file; overrides the path from experiment.yaml",
    )
    parser.add_argument("--n-queries", type=int, default=None,
                        help="Number of queries to sample; overrides rag.yaml sample_queries")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel threads for LLM generate+judge calls")
    args = parser.parse_args()

    exp_cfg = load_experiment_config(args.config)
    db_cfg = load_databases_config(args.databases_config)
    rag_cfg = load_rag_config(args.rag_config)

    queries_path = args.queries if args.queries else exp_cfg.paths.queries
    queries = load_queries(queries_path)
    rng = random.Random(exp_cfg.random_seed)
    n_sample = args.n_queries if args.n_queries is not None else rag_cfg.eval.sample_queries
    sample = rng.sample(queries, min(n_sample, len(queries)))

    adapter = get_adapter(args.db, db_cfg)
    retriever = Retriever(
        adapter=adapter,
        top_k=args.top_k,
        embedding_model=exp_cfg.embedding.model_name,
        embedding_mode="real",
    )
    generator = Generator(
        model=rag_cfg.judge_llm.model,
        temperature=rag_cfg.judge_llm.temperature,
        max_tokens=rag_cfg.judge_llm.max_tokens,
    )
    judge = LLMJudge(
        model=rag_cfg.judge_llm.model,
        temperature=rag_cfg.judge_llm.temperature,
        max_tokens=rag_cfg.judge_llm.max_tokens,
        repetitions=rag_cfg.eval.repetitions,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Phase 1: retrieving context for %d queries …", len(sample))
    retrieved: list[tuple] = []
    with adapter:
        for query in sample:
            context_chunks = retriever.retrieve(query.question)
            context_text = "\n\n".join(c["text"] for c in context_chunks)
            retrieved.append((query, context_chunks, context_text))

    logger.info("Phase 2: generating and judging %d answers with %d workers …",
                len(retrieved), args.workers)

    def _process_one(item: tuple) -> dict | None:
        query, context_chunks, context_text = item
        try:
            answer = generator.generate(query.question, context_chunks)
            scores = judge.score_rag_answer(query.question, context_text, answer)
        except Exception as exc:
            logger.error("Query %s failed: %s", query.id, exc)
            return None
        return {
            "database": args.db,
            "dataset_size": args.size,
            "top_k": args.top_k,
            "query_id": query.id,
            "question": query.question,
            "answer": answer,
            **scores,
        }

    write_lock = threading.Lock()
    completed = 0
    errors = 0

    with open(out, "a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_process_one, item): item[0].id for item in retrieved}
            for future in as_completed(futures):
                record = future.result()
                if record is None:
                    errors += 1
                    continue
                with write_lock:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                completed += 1
                logger.info("[%d/%d] Evaluated query %s", completed, len(retrieved), record["query_id"])

    logger.info("RAG eval complete → %s  (errors=%d)", out, errors)

    logger.info("RAG eval complete → %s", out)


if __name__ == "__main__":
    main()
