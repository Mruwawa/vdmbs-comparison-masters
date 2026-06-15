"""Compute Recall@k and Precision@k from saved search results.

Usage
-----
  python scripts/run_quality_eval.py --results-dir results/raw --output results/aggregated/quality_metrics.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from vectordb_benchmark.data.ground_truth import load_ground_truth
from vectordb_benchmark.eval.retrieval_metrics import evaluate_run
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute retrieval quality metrics")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--ground-truth-geometry", default="data/ground_truth/geometry.jsonl")
    parser.add_argument("--ground-truth-semantic", default="data/ground_truth/semantic.jsonl")
    parser.add_argument("--output", default="results/aggregated/quality_metrics.csv")
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument(
        "--run-id-pattern",
        default="search_*.jsonl",
        help="Glob pattern to select per-query result files "
             "(e.g. 'search_*_j2*.jsonl' to evaluate only J2 runs, "
             "default: 'search_*.jsonl' = all runs)",
    )
    args = parser.parse_args()

    geometry_gt = load_ground_truth(args.ground_truth_geometry)
    semantic_gt = load_ground_truth(args.ground_truth_semantic)

    geometry_map = {rec["query_index"]: rec["relevant_ids"] for rec in geometry_gt}
    semantic_map = {rec["query_index"]: rec["relevant_ids"] for rec in semantic_gt}

    results_dir = Path(args.results_dir)
    rows: list[dict] = []

    per_query_files = [
        f for f in sorted(results_dir.glob(args.run_id_pattern))
        if f.name != "search_aggregated.jsonl"
    ]

    for jsonl_file in per_query_files:
        logger.info("Processing %s …", jsonl_file.name)
        with open(jsonl_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)

                if rec.get("status") != "ok":
                    continue

                q_idx = rec.get("query_index")
                result_ids = rec.get("result_ids", [])

                if q_idx is None or not result_ids:
                    continue

                geo_ids = geometry_map.get(q_idx, [])
                sem_ids = semantic_map.get(q_idx, [])
                metrics = evaluate_run(result_ids, geo_ids, sem_ids, k_values=args.k_values)

                run_id: str = rec.get("run_id", "")
                parts = run_id.split("_")
                adapter = parts[0] if parts else "unknown"
                dataset_size = int(parts[1][1:]) if len(parts) > 1 and parts[1].startswith("n") else None
                top_k = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith("k") else None
                filter_enabled = run_id.endswith("filter_true")

                rows.append(
                    {
                        "adapter": adapter,
                        "dataset_size": dataset_size,
                        "top_k": top_k,
                        "filter_enabled": filter_enabled,
                        "query_id": rec.get("query_id"),
                        "query_index": q_idx,
                        **metrics,
                    }
                )

    if not rows:
        logger.warning("No search result files found in %s", results_dir)
        return

    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Quality metrics saved to %s (%d rows)", out, len(df))


if __name__ == "__main__":
    main()
