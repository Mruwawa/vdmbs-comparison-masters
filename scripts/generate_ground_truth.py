"""Generate geometric and semantic ground truth for retrieval quality evaluation.

Geometric GT
------------
Brute-force exact kNN over all corpus embeddings using cosine similarity.
Each query gets a ranked list of the nearest *top_k* corpus chunks.

Semantic (article-source) GT
-----------------------------
Every chunk that belongs to the same Wikipedia article as the source chunk
of a query is considered relevant.  Relevance here is article-level, not
rank-ordered.

Usage
-----
  python scripts/generate_ground_truth.py
  python scripts/generate_ground_truth.py --top-k 50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.data.ground_truth import (
    build_geometric_ground_truth,
    save_ground_truth,
)
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_QUERIES = "data/queries/queries.jsonl"
DEFAULT_EMBEDDINGS = "data/embeddings/documents_10k.parquet"
DEFAULT_GT_DIR = "data/ground_truth"
DEFAULT_TOP_K = 100


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate geometric and semantic ground truth")
    parser.add_argument("--queries", default=DEFAULT_QUERIES, help="Path to queries.jsonl")
    parser.add_argument("--embeddings", default=DEFAULT_EMBEDDINGS, help="Path to embeddings parquet")
    parser.add_argument("--gt-dir", default=DEFAULT_GT_DIR, help="Output directory for GT files")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k for geometric GT")
    args = parser.parse_args()

    logger.info("Loading queries from %s …", args.queries)
    queries: list[dict] = []
    with open(args.queries, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                queries.append(json.loads(line))
    logger.info("Loaded %d queries", len(queries))

    if "source_document_id" not in queries[0]:
        raise ValueError(
            "'source_document_id' missing from queries.jsonl. "
            "Re-run generate_queries.py first."
        )

    logger.info("Loading corpus embeddings from %s …", args.embeddings)
    import pandas as pd

    df = pd.read_parquet(args.embeddings)
    logger.info("Loaded %d corpus documents", len(df))

    corpus_ids: list[str] = [str(row_id) for row_id in df["id"]]
    corpus_doc_ids: list[str] = df["document_id"].tolist()
    corpus_emb_matrix = np.array(df["embedding"].tolist(), dtype=np.float32)

    logger.info("Building geometric GT (brute-force kNN, top_k=%d) …", args.top_k)
    query_embeddings = [q["embedding"] for q in queries]
    geo_gt = build_geometric_ground_truth(
        query_embeddings,
        corpus_emb_matrix.tolist(),
        corpus_ids,
        top_k=args.top_k,
    )
    out_geo = Path(args.gt_dir) / "geometry.jsonl"
    save_ground_truth(geo_gt, out_geo)
    logger.info("Geometric GT saved: %d records → %s", len(geo_gt), out_geo)

    logger.info("Building semantic GT (article-source grouping) …")
    doc_to_chunks: dict[str, list[str]] = defaultdict(list)
    for chunk_id, doc_id in zip(corpus_ids, corpus_doc_ids):
        doc_to_chunks[doc_id].append(chunk_id)

    semantic_gt = []
    missing = 0
    for i, q in enumerate(queries):
        src_doc = q["source_document_id"]
        relevant = doc_to_chunks.get(src_doc, [])
        if not relevant:
            missing += 1
        semantic_gt.append({"query_index": i, "relevant_ids": relevant})

    if missing:
        logger.warning(
            "%d queries have no matching corpus chunks (source_document_id not found)", missing
        )

    out_sem = Path(args.gt_dir) / "semantic.jsonl"
    save_ground_truth(semantic_gt, out_sem)
    avg_rel = sum(len(r["relevant_ids"]) for r in semantic_gt) / max(len(semantic_gt), 1)
    logger.info(
        "Semantic GT saved: %d records, avg %.1f relevant/query → %s",
        len(semantic_gt), avg_rel, out_sem,
    )


if __name__ == "__main__":
    main()
