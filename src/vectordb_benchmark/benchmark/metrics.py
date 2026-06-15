"""Latency and throughput metrics for the search benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_latency_summary(
    latencies_ms: list[float],
    elapsed_sec: float,
    error_count: int = 0,
    timeout_count: int = 0,
) -> dict[str, Any]:
    """Aggregate per-query latencies into summary statistics.

    Parameters
    ----------
    latencies_ms:   Per-query latencies in milliseconds (successful queries only).
    elapsed_sec:    Wall-clock time for the entire measurement window (seconds).
    error_count:    Number of queries that ended with an error.
    timeout_count:  Number of queries that timed out.

    Returns
    -------
    Dict with keys: p50_ms, p95_ms, p99_ms, mean_latency_ms, std_latency_ms,
    qps, error_rate, timeout_rate.
    """
    n_total = len(latencies_ms) + error_count + timeout_count
    valid = [l for l in latencies_ms if l is not None and l >= 0]

    if not valid:
        return {
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "mean_latency_ms": 0.0,
            "std_latency_ms": 0.0,
            "qps": 0.0,
            "error_rate": 1.0 if n_total > 0 else 0.0,
            "timeout_rate": 0.0,
        }

    arr = np.array(valid, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_latency_ms": float(np.mean(arr)),
        "std_latency_ms": float(np.std(arr)),
        "qps": n_total / elapsed_sec if elapsed_sec > 0 else 0.0,
        "error_rate": error_count / n_total if n_total > 0 else 0.0,
        "timeout_rate": timeout_count / n_total if n_total > 0 else 0.0,
    }
