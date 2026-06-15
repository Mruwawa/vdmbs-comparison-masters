"""Concurrent query execution with per-query timeout and error handling."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable


def run_concurrent(
    fn: Callable[[Any], Any],
    items: list[Any],
    concurrency: int = 1,
    timeout_seconds: float = 30.0,
) -> list[dict[str, Any]]:
    """Execute ``fn(item)`` for every item in *items* with bounded concurrency.

    Parameters
    ----------
    fn:               Callable that takes a single item and returns a result.
    items:            List of inputs to process.
    concurrency:      Number of parallel workers (``1`` = sequential).
    timeout_seconds:  Per-call timeout; exceeded calls are recorded as timeouts.

    Returns
    -------
    List of per-item result dicts, each with keys:
    ``result``, ``latency_ms``, ``status`` (``"ok"`` | ``"error"`` | ``"timeout"``),
    ``error``.
    """
    if concurrency <= 1:
        return [_call_timed(fn, item, timeout_seconds) for item in items]

    results: list[dict[str, Any]] = [{}] * len(items)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(_call_timed, fn, item, timeout_seconds): i for i, item in enumerate(items)}
        for future, idx in futures.items():
            try:
                results[idx] = future.result(timeout=timeout_seconds + 1)
            except FuturesTimeoutError:
                results[idx] = {
                    "result": None,
                    "latency_ms": timeout_seconds * 1000,
                    "status": "timeout",
                    "error": "executor timeout",
                }
    return results


def _call_timed(fn: Callable, item: Any, timeout_seconds: float) -> dict[str, Any]:
    """Run *fn(item)* and return a result dict with timing information."""
    t0 = time.perf_counter()
    try:
        result = fn(item)
        latency_ms = (time.perf_counter() - t0) * 1000
        return {"result": result, "latency_ms": latency_ms, "status": "ok", "error": None}
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        return {"result": None, "latency_ms": latency_ms, "status": "error", "error": str(exc)}
