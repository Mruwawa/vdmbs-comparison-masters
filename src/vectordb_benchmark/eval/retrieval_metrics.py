"""Recall@k and Precision@k for retrieval quality evaluation."""

from __future__ import annotations


def recall_at_k(result_ids: list[str], gt_ids: list[str], k: int) -> float:
    """Fraction of the top-k ground-truth items that appear in the top-k results.

    Consistent with the definition used in the thesis::

        recall@k = |retrieved[:k] ∩ gt[:k]| / k

    Parameters
    ----------
    result_ids: Ordered list of retrieved document IDs (best first).
    gt_ids:     Ordered list of ground-truth IDs (best first).
    k:          Cut-off rank.
    """
    if k <= 0 or not gt_ids:
        return 0.0
    retrieved = set(result_ids[:k])
    relevant = set(gt_ids[:k])
    return len(retrieved & relevant) / k


def precision_at_k(result_ids: list[str], gt_ids: list[str], k: int) -> float:
    """Fraction of the top-k retrieved items that are in the semantic ground truth.

    Consistent with the definition used in the thesis::

        precision@k = |retrieved[:k] ∩ gt_semantic| / k

    Parameters
    ----------
    result_ids: Ordered list of retrieved document IDs (best first).
    gt_ids:     Full set of semantically relevant ground-truth IDs (unordered).
    k:          Cut-off rank.
    """
    if k <= 0:
        return 0.0
    retrieved = set(result_ids[:k])
    relevant = set(gt_ids)
    return len(retrieved & relevant) / k


def evaluate_run(
    result_ids: list[str],
    geometry_gt_ids: list[str],
    semantic_gt_ids: list[str],
    k_values: list[int] = (5, 10, 20),
) -> dict[str, float]:
    """Compute Recall@k and Precision@k for each k in *k_values*."""
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(result_ids, geometry_gt_ids, k)
        metrics[f"precision@{k}"] = precision_at_k(result_ids, semantic_gt_ids, k)
    return metrics
