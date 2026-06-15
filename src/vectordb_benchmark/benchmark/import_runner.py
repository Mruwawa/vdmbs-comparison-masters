"""Import runner — loads data into a target database and records import metrics."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

try:
    import psutil as _psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

from ..data.models import DocumentRecord
from ..db.base import VectorDbAdapter
from ..logging import get_logger

logger = get_logger(__name__)


class ImportRunner:
    """Orchestrates the full data import pipeline for a single adapter."""

    def __init__(
        self,
        adapter: VectorDbAdapter,
        batch_size: int = 1000,
        results_dir: str = "results/raw",
    ) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.results_dir = Path(results_dir)

    def run(
        self,
        records: list[DocumentRecord],
        dataset_size: int | None = None,
        data_volume_path: str | None = None,
    ) -> dict[str, Any]:
        """Import *records* into the adapter database and return metric dict.

        Parameters
        ----------
        records:           Records to import.
        dataset_size:      Logical dataset size to store in metrics.
        data_volume_path:  If given, the disk usage of this directory is measured
                           after import (e.g. the Docker volume mount point).

        Steps
        -----
        1. reset()
        2. create_schema()
        3. insert in batches
        4. build_index()
        """
        run_id = str(uuid.uuid4())
        n = len(records)
        logger.info(
            "Starting import: adapter=%s records=%d batch_size=%d run_id=%s",
            self.adapter.name, n, self.batch_size, run_id,
        )

        rss_before_mb: float | None = None
        if _HAS_PSUTIL:
            try:
                proc = _psutil.Process()
                rss_before_mb = proc.memory_info().rss / (1024 ** 2)
            except Exception:
                pass

        t_reset_start = time.perf_counter()
        self.adapter.reset()
        self.adapter.create_schema()
        t_reset_end = time.perf_counter()

        t_insert_start = time.perf_counter()
        for i in range(0, n, self.batch_size):
            batch = records[i : i + self.batch_size]
            self.adapter.insert_batch(batch)
            logger.debug("Inserted batch %d/%d", i // self.batch_size + 1, -(-n // self.batch_size))
        t_insert_end = time.perf_counter()

        t_index_start = time.perf_counter()
        self.adapter.build_index()
        t_index_end = time.perf_counter()

        rss_after_mb: float | None = None
        rss_delta_mb: float | None = None
        if _HAS_PSUTIL:
            try:
                rss_after_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
                if rss_before_mb is not None:
                    rss_delta_mb = round(rss_after_mb - rss_before_mb, 1)
                rss_before_mb = round(rss_before_mb, 1) if rss_before_mb is not None else None
            except Exception:
                pass

        disk_usage_mb: float | None = None
        if data_volume_path:
            try:
                total_bytes = sum(
                    f.stat().st_size
                    for f in Path(data_volume_path).rglob("*")
                    if f.is_file()
                )
                disk_usage_mb = round(total_bytes / (1024 ** 2), 1)
            except Exception as exc:
                logger.warning("Could not measure disk usage at %s: %s", data_volume_path, exc)

        metrics: dict[str, Any] = {
            "run_id": run_id,
            "adapter": self.adapter.name,
            "records": n,
            "dataset_size": dataset_size or n,
            "batch_size": self.batch_size,
            "time_reset_s": round(t_reset_end - t_reset_start, 4),
            "time_insert_s": round(t_insert_end - t_insert_start, 4),
            "time_index_s": round(t_index_end - t_index_start, 4),
            "time_total_s": round(t_index_end - t_reset_start, 4),
            "throughput_rps": round(n / max(t_insert_end - t_insert_start, 1e-9), 2),
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "rss_delta_mb": rss_delta_mb,
            "disk_usage_mb": disk_usage_mb,
        }
        self._save_metrics(metrics)
        logger.info(
            "Import done: %d records in %.2fs (%.0f rec/s)",
            n, metrics["time_total_s"], metrics["throughput_rps"],
        )
        return metrics

    def _save_metrics(self, metrics: dict[str, Any]) -> None:
        """Append a metrics record to a JSONL file in results_dir."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        run_id = metrics.get("run_id", str(uuid.uuid4()))
        path = self.results_dir / f"import_{self.adapter.name}.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        logger.info("Import metrics saved to %s", path)
