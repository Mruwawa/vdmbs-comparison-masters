"""Run LLM-as-a-Judge evaluation on retrieved chunks (J4).

For each sampled query the script fetches the top-k results from the saved
per-query benchmark file and asks the LLM judge to score every chunk.
The script requires OPENAI_API_KEY for the configured judge model.

Estimated cost (gpt-5.4-mini, 200 queries × top-5 × 3 reps × 3 DBs):
  ~9000 requests × ~350 tokens ≈ 3.15M tokens ≈ $1-3

Usage
-----
  python scripts/run_retrieval_judge.py
  python scripts/run_retrieval_judge.py --n-queries 50 --top-k 5 --model gpt-5.4-mini
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_dotenv = _ROOT / ".env"
if _dotenv.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_dotenv)
    except ModuleNotFoundError:
        for _line in _dotenv.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _, _v = _line.partition("=")
                os.environ.setdefault(_k.strip(), _v.strip())

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.eval.llm_judge import LLMJudge
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RESULTS_DIR = "results/raw"
DEFAULT_OUTPUT = "results/aggregated/llm_judge_retrieval.jsonl"
DEFAULT_QUERIES = "data/queries/queries_j4_good.jsonl"
DEFAULT_CHUNKS = "data/processed/chunks_10k.jsonl"
DEFAULT_N_QUERIES = 50
DEFAULT_TOP_K = 10
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_REPETITIONS = 5
DEFAULT_SEED = 42


def _load_queries(path: str) -> dict[int, dict]:
    """Return {query_index: query_record} mapping."""
    queries: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                queries[i] = json.loads(line)
    return queries


def _load_chunk_texts(path: str) -> dict[str, str]:
    """Return {chunk_id: text} mapping from chunks JSONL."""
    texts: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                texts[str(r["id"])] = r["text"]
    return texts


def _load_per_query_results(results_dir: str, pattern: str = "search_*.jsonl") -> dict[str, list[dict]]:
    """Return {run_id: [per_query_record, ...]} for files matching *pattern*."""
    runs: dict[str, list[dict]] = {}
    for f in sorted(Path(results_dir).glob(pattern)):
        if f.name == "search_aggregated.jsonl":
            continue
        records: list[dict] = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
        if records:
            run_id = records[0].get("run_id", f.stem)
            runs[run_id] = records
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM-as-a-Judge retrieval evaluation (J4)")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--queries", default=DEFAULT_QUERIES)
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    parser.add_argument("--n-queries", type=int, default=DEFAULT_N_QUERIES, help="Number of random queries to evaluate")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of top chunks to score per query")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--filter", default="false", help="Evaluate filter=true or filter=false runs")
    parser.add_argument("--workers", type=int, default=20, help="Number of parallel threads for LLM scoring")
    parser.add_argument(
        "--run-id-pattern",
        default="search_*.jsonl",
        help="Glob to select result files (e.g. 'search_*_j4.jsonl'); "
             "use this to avoid mixing J4 query indices with other runs",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY environment variable is not set")
        sys.exit(1)

    filter_tag = "filter_true" if args.filter.lower() in ("true", "1", "yes") else "filter_false"

    logger.info("Loading queries from %s …", args.queries)
    all_queries = _load_queries(args.queries)

    logger.info("Loading chunk texts from %s …", args.chunks)
    chunk_texts = _load_chunk_texts(args.chunks)

    logger.info("Loading per-query benchmark results from %s …", args.results_dir)
    all_runs = _load_per_query_results(args.results_dir, pattern=args.run_id_pattern)

    runs = {rid: recs for rid, recs in all_runs.items() if filter_tag in rid}
    if not runs:
        logger.error("No benchmark files found matching tag '%s' in %s", filter_tag, args.results_dir)
        sys.exit(1)
    logger.info("Found %d run(s): %s", len(runs), list(runs.keys()))

    common_indices: set[int] = set()
    for recs in runs.values():
        ok_indices = {r["query_index"] for r in recs if r.get("status") == "ok" and r.get("result_ids")}
        common_indices = ok_indices if not common_indices else common_indices & ok_indices

    rng = random.Random(args.seed)
    n = min(args.n_queries, len(common_indices))
    sampled_indices = sorted(rng.sample(sorted(common_indices), n))
    logger.info("Sampled %d query indices for evaluation", len(sampled_indices))

    judge = LLMJudge(
        model=args.model,
        temperature=0.0,
        max_tokens=256,
        repetitions=args.repetitions,
        api_key=api_key,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_calls = len(sampled_indices) * args.top_k * len(runs) * args.repetitions
    logger.info(
        "Estimated API calls: %d queries × %d chunks × %d runs × %d reps = %d  (workers=%d)",
        len(sampled_indices), args.top_k, len(runs), args.repetitions, total_calls, args.workers,
    )

    run_index: dict[str, dict[int, dict]] = {}
    for run_id, recs in runs.items():
        run_index[run_id] = {r["query_index"]: r for r in recs if r.get("status") == "ok"}

    work_items: list[tuple] = []
    for q_idx in sampled_indices:
        question = all_queries[q_idx]["question"]
        for run_id, qmap in run_index.items():
            rec = qmap.get(q_idx)
            if not rec:
                continue
            result_ids = rec.get("result_ids", [])[:args.top_k]
            for rank, chunk_id in enumerate(result_ids, start=1):
                chunk_text = chunk_texts.get(chunk_id, "")
                if not chunk_text:
                    logger.debug("Chunk text not found for id=%s", chunk_id)
                    continue
                work_items.append((q_idx, run_id, rank, chunk_id, chunk_text, question))

    def _score_one(item: tuple) -> dict:
        q_idx, run_id, rank, chunk_id, chunk_text, question = item
        result = judge.score_chunk(question, chunk_text)
        adapter_name = run_id.split("_")[0]
        return {
            "adapter": adapter_name,
            "run_id": run_id,
            "query_index": q_idx,
            "query_id": all_queries[q_idx]["id"],
            "chunk_id": chunk_id,
            "rank": rank,
            "score": result["score"],
            "justification": result["justification"],
            "scores": result["scores"],
        }

    completed = 0
    errors = 0
    write_lock = threading.Lock()

    with open(out_path, "w", encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_score_one, item): item for item in work_items}
            for future in as_completed(futures):
                try:
                    row = future.result()
                    with write_lock:
                        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_fh.flush()
                    completed += 1
                    if completed % 50 == 0:
                        logger.info("Progress: %d / %d chunks scored", completed, len(work_items))
                except Exception as exc:
                    item = futures[future]
                    logger.error("Judge failed for query=%d chunk=%s run=%s: %s",
                                 item[0], item[3], item[1], exc)
                    errors += 1

    logger.info(
        "Done. Saved %d scored chunks to %s  (errors=%d)",
        completed, out_path, errors,
    )

    try:
        import pandas as pd
        df = pd.read_json(out_path, lines=True)
        summary = df.groupby("adapter")["score"].agg(["mean", "median", "count"]).round(3)
        print("\nJ4 LLM-Judge summary (score 0-5):")
        print(summary.to_string())
    except Exception:
        pass


if __name__ == "__main__":
    main()
