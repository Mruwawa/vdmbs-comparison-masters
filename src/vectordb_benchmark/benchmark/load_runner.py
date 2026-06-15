"""Load runner — sustained concurrent load test (QPS ramp / sustained throughput)."""

from __future__ import annotations

from typing import Any

from ..data.models import QueryRecord
from ..db.base import VectorDbAdapter
from ..logging import get_logger

logger = get_logger(__name__)


class LoadRunner:
    """Run a sustained load test and measure throughput over time.

    Unlike :class:`~vectordb_benchmark.benchmark.search_runner.SearchRunner`,
    which focuses on latency distribution, LoadRunner is optimised for
    measuring maximum achievable QPS and latency under varying concurrency.
    """

    def __init__(
        self,
        adapter: VectorDbAdapter,
        top_k: int = 10,
        duration_seconds: float = 60.0,
        concurrency: int = 10,
        results_dir: str = "results/raw",
    ) -> None:
        self.adapter = adapter
        self.top_k = top_k
        self.duration_seconds = duration_seconds
        self.concurrency = concurrency
        self.results_dir = results_dir

    def run(self, queries: list[QueryRecord]) -> dict[str, Any]:
        """Run the load test and return summary metrics."""
        raise NotImplementedError
