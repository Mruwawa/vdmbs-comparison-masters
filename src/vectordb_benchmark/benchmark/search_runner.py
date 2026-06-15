"""Search benchmark runner — executes warmup + measurement queries and records results."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from ..data.models import QueryRecord
from ..db.base import VectorDbAdapter
from ..benchmark.concurrency import run_concurrent
from ..benchmark.metrics import compute_latency_summary
from ..logging import get_logger

logger = get_logger(__name__)


class SearchRunner:
    """Runs vectorised searches against an adapter and persists per-query records."""

    def __init__(
        self,
        adapter: VectorDbAdapter,
        top_k: int = 10,
        concurrency: int = 1,
        filter_enabled: bool = False,
        filters: dict[str, Any] | None = None,
        timeout_seconds: float = 30.0,
        warmup_queries: int = 200,
        measurement_queries: int = 1000,
        dataset_size: int = 0,
        results_dir: str = "results/raw",
        run_tag: str = "",
    ) -> None:
        self.adapter = adapter
        self.top_k = top_k
        self.concurrency = concurrency
        self.filter_enabled = filter_enabled
        self.filters = filters if filter_enabled else None
        self.timeout_seconds = timeout_seconds
        self.warmup_queries = warmup_queries
        self.measurement_queries = measurement_queries
        self.dataset_size = dataset_size
        self.results_dir = Path(results_dir)
        self.run_tag = run_tag

    def run(self, queries: list[QueryRecord]) -> dict[str, Any]:
        """Execute warmup + measurement phases and return aggregated metrics.

        Returns
        -------
        Dict with aggregated stats (p50, p95, p99, qps, etc.) and a
        ``per_query`` list of individual records.
        """
        import random

        run_id = self._build_run_id()
        rng = random.Random(42)

        all_queries = list(queries)
        if not all_queries:
            raise ValueError("No queries provided to SearchRunner.run()")

        def _search(q: QueryRecord) -> list[dict[str, Any]]:
            return self.adapter.search(q.embedding, self.top_k, self.filters)

        n_warmup = min(self.warmup_queries, len(all_queries))
        warmup_pool = rng.choices(all_queries, k=n_warmup)
        logger.info("Warmup: %d queries …", n_warmup)
        run_concurrent(_search, warmup_pool, self.concurrency, self.timeout_seconds)

        n_measure = min(self.measurement_queries, len(all_queries))
        measure_pool = rng.choices(all_queries, k=n_measure)
        logger.info("Measurement: %d queries (concurrency=%d) …", n_measure, self.concurrency)

        query_id_to_index = {q.id: i for i, q in enumerate(queries)}

        t_start = time.time()
        raw_results = run_concurrent(_search, measure_pool, self.concurrency, self.timeout_seconds)
        elapsed = time.time() - t_start

        ok_latencies: list[float] = []
        error_count = 0
        timeout_count = 0
        per_query_records: list[dict[str, Any]] = []

        for q, r in zip(measure_pool, raw_results):
            if r["status"] == "ok":
                ok_latencies.append(r["latency_ms"])
            elif r["status"] == "timeout":
                timeout_count += 1
            else:
                error_count += 1
                logger.debug("Query error: %s", r["error"])

            hits = r.get("result") or []
            per_query_records.append({
                "run_id": run_id,
                "query_id": q.id,
                "query_index": query_id_to_index.get(q.id, -1),
                "latency_ms": r["latency_ms"],
                "status": r["status"],
                "error": r["error"],
                "result_ids": [h["id"] for h in hits],
            })

        summary = compute_latency_summary(ok_latencies, elapsed, error_count, timeout_count)
        metrics: dict[str, Any] = {
            "run_id": run_id,
            "adapter": self.adapter.name,
            "dataset_size": self.dataset_size,
            "top_k": self.top_k,
            "concurrency": self.concurrency,
            "filter_enabled": self.filter_enabled,
            "n_warmup": n_warmup,
            "n_measured": n_measure,
            **summary,
        }

        self._save_per_query_records(per_query_records)
        self._save_aggregated(metrics)

        logger.info(
            "Done: p50=%.1f ms  p95=%.1f ms  p99=%.1f ms  QPS=%.1f  errors=%d",
            metrics["p50_ms"], metrics["p95_ms"], metrics["p99_ms"],
            metrics["qps"], error_count,
        )
        return metrics

    def _build_run_id(self) -> str:
        filter_tag = "filter_true" if self.filter_enabled else "filter_false"
        base = (
            f"{self.adapter.name}_n{self.dataset_size}"
            f"_k{self.top_k}_c{self.concurrency}_{filter_tag}"
        )
        return f"{base}_{self.run_tag}" if self.run_tag else base

    def _save_per_query_records(self, records: list[dict[str, Any]]) -> None:
        """Append per-query records to a JSONL file in results_dir."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        run_id = self._build_run_id()
        path = self.results_dir / f"search_{run_id}.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logger.info("Saved %d per-query records to %s", len(records), path)

    def _save_aggregated(self, metrics: dict[str, Any]) -> None:
        """Append aggregated metrics to a JSONL file in results_dir."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / "search_aggregated.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")
