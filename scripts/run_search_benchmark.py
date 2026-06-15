"""Run the search latency benchmark for a single database configuration.

Usage
-----
  python scripts/run_search_benchmark.py --db qdrant --size 10000 --top-k 10 --concurrency 1 --filter false
  python scripts/run_search_benchmark.py --db redis  --size 10000 --top-k 10 --concurrency 10 --filter true
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.config import load_databases_config, load_experiment_config
from vectordb_benchmark.data.loader import load_queries
from vectordb_benchmark.db import get_adapter
from vectordb_benchmark.benchmark.search_runner import SearchRunner
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def _parse_bool(value: str) -> bool:
    return value.lower() in ("true", "1", "yes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vector search benchmark")
    parser.add_argument("--db", required=True, choices=["milvus", "qdrant", "redis", "mock"])
    parser.add_argument("--size", type=int, required=True, help="Dataset size used during import")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--filter", default="false", help="Enable metadata filter (true/false)")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--databases-config", default="config/databases.yaml")
    parser.add_argument(
        "--queries",
        default=None,
        help="Path to queries JSONL file; overrides the path from experiment.yaml",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional tag appended to the run_id/filename to distinguish different query sets "
             "(e.g. 'j2' → search_qdrant_n10000_k10_c1_filter_false_j2.jsonl)",
    )
    args = parser.parse_args()

    filter_enabled = _parse_bool(args.filter)

    exp_cfg = load_experiment_config(args.config)
    db_cfg = load_databases_config(args.databases_config)

    queries_path = args.queries if args.queries else exp_cfg.paths.queries
    queries = load_queries(queries_path)

    adapter = get_adapter(args.db, db_cfg)
    runner = SearchRunner(
        adapter=adapter,
        top_k=args.top_k,
        concurrency=args.concurrency,
        filter_enabled=filter_enabled,
        filters={exp_cfg.filters.default_field: exp_cfg.filters.default_value} if filter_enabled else None,
        timeout_seconds=exp_cfg.timeout_seconds,
        warmup_queries=exp_cfg.warmup_queries,
        measurement_queries=exp_cfg.measurement_queries,
        dataset_size=args.size,
        results_dir=exp_cfg.paths.results_raw,
        run_tag=args.run_tag,
    )

    logger.info(
        "Starting benchmark → %s | size=%d | top_k=%d | concurrency=%d | filter=%s",
        args.db, args.size, args.top_k, args.concurrency, filter_enabled,
    )
    with adapter:
        metrics = runner.run(queries)

    logger.info("Benchmark complete: %s", metrics)


if __name__ == "__main__":
    main()
