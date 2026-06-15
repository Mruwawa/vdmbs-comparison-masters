"""Aggregate raw JSONL results into summary CSV files.

Usage
-----
  python scripts/aggregate_results.py --results-dir results/raw --output-dir results/aggregated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from vectordb_benchmark.benchmark.metrics import compute_latency_summary
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def aggregate_search_latency(results_dir: Path) -> pd.DataFrame:
    """Read per-query search records and compute aggregated latency stats."""
    rows: list[dict] = []
    for f in sorted(results_dir.glob("search_*.jsonl")):
        records: list[dict] = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            continue
        first = records[0]
        ok_latencies = [r["latency_ms"] for r in records if r.get("status") == "ok"]
        error_count = sum(1 for r in records if r.get("status") == "error")
        timeout_count = sum(1 for r in records if r.get("status") == "timeout")
        elapsed = sum(r.get("latency_ms", 0) for r in records) / 1000
        stats = compute_latency_summary(ok_latencies, elapsed, error_count, timeout_count)
        rows.append(
            {
                "database": first.get("database"),
                "dataset_size": first.get("dataset_size"),
                "top_k": first.get("top_k"),
                "concurrency": first.get("concurrency"),
                "filter_enabled": first.get("filter_enabled"),
                **stats,
            }
        )
    return pd.DataFrame(rows)


def aggregate_imports(results_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for f in sorted(results_dir.glob("import_*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate benchmark results")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--output-dir", default="results/aggregated")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_latency = aggregate_search_latency(results_dir)
    if not df_latency.empty:
        path = output_dir / "search_latency.csv"
        df_latency.to_csv(path, index=False)
        logger.info("search_latency.csv: %d rows → %s", len(df_latency), path)

    df_import = aggregate_imports(results_dir)
    if not df_import.empty:
        path = output_dir / "import_metrics.csv"
        df_import.to_csv(path, index=False)
        logger.info("import_metrics.csv: %d rows → %s", len(df_import), path)

    logger.info("Aggregation complete.")


if __name__ == "__main__":
    main()
