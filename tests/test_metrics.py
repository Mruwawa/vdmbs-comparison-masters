"""Tests for latency metrics and retrieval quality metrics."""

from __future__ import annotations

import pytest

from vectordb_benchmark.benchmark.metrics import compute_latency_summary
from vectordb_benchmark.eval.retrieval_metrics import evaluate_run, precision_at_k, recall_at_k




def test_recall_at_k_perfect() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "b", "c"], k=3) == 1.0


def test_recall_at_k_zero() -> None:
    assert recall_at_k(["x", "y"], ["a", "b"], k=2) == 0.0


def test_recall_at_k_partial() -> None:
    result = recall_at_k(["a", "x", "c"], ["a", "b", "c"], k=3)
    assert round(result, 6) == round(2 / 3, 6)


def test_recall_at_k_empty_gt() -> None:
    assert recall_at_k(["a", "b"], [], k=2) == 0.0


def test_recall_at_k_zero_k() -> None:
    assert recall_at_k(["a"], ["a"], k=0) == 0.0




def test_precision_at_k_perfect() -> None:
    assert precision_at_k(["a", "b", "c"], ["a", "b", "c", "d"], k=3) == 1.0


def test_precision_at_k_zero() -> None:
    assert precision_at_k(["x", "y"], ["a", "b"], k=2) == 0.0


def test_precision_at_k_partial() -> None:
    result = precision_at_k(["a", "x", "b"], ["a", "b", "c"], k=3)
    assert round(result, 6) == round(2 / 3, 6)


def test_precision_at_k_zero_k() -> None:
    assert precision_at_k(["a"], ["a"], k=0) == 0.0




def test_evaluate_run_returns_all_k_values() -> None:
    metrics = evaluate_run(["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"], k_values=[5, 10])
    assert "recall@5" in metrics
    assert "recall@10" in metrics
    assert "precision@5" in metrics
    assert "precision@10" in metrics




def test_compute_latency_summary_basic() -> None:
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0]
    summary = compute_latency_summary(latencies, elapsed_sec=1.0)
    assert summary["p50_ms"] == 30.0
    assert summary["qps"] == 5.0
    assert "p95_ms" in summary
    assert "p99_ms" in summary
    assert "mean_latency_ms" in summary
    assert "std_latency_ms" in summary
    assert summary["error_rate"] == 0.0
    assert summary["timeout_rate"] == 0.0


def test_compute_latency_summary_empty() -> None:
    summary = compute_latency_summary([], elapsed_sec=1.0)
    assert summary["p50_ms"] == 0.0
    assert summary["qps"] == 0.0


def test_compute_latency_summary_with_errors() -> None:
    latencies = [10.0, 20.0]
    summary = compute_latency_summary(latencies, elapsed_sec=1.0, error_count=1, timeout_count=1)
    assert summary["error_rate"] == pytest.approx(0.25)
    assert summary["timeout_rate"] == pytest.approx(0.25)
    assert summary["qps"] == pytest.approx(4.0)


def test_compute_latency_summary_p95_gt_p50() -> None:
    latencies = list(range(1, 101))
    summary = compute_latency_summary([float(x) for x in latencies], elapsed_sec=1.0)
    assert summary["p95_ms"] > summary["p50_ms"]
    assert summary["p99_ms"] >= summary["p95_ms"]
