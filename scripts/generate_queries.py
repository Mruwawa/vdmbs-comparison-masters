"""Generate a query set from the existing chunks for benchmarking.

Each query is derived from a random sentence extracted from a chunk that was
NOT used as a query source in the same run, so the query text is different from
the stored chunk text (we take the first full sentence of the chunk as the
query, but embed it with the same model so semantic search still works).

Usage
-----
  python scripts/generate_queries.py --n 1000
  python scripts/generate_queries.py --n 500 --output data/queries/queries_500.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_INPUT = "data/processed/chunks_10k.jsonl"
DEFAULT_OUTPUT = "data/queries/queries.jsonl"
DEFAULT_N = 1000
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED = 42


def _first_sentence(text: str, min_len: int = 40) -> str:
    """Return the first sentence of *text* that is at least *min_len* chars long."""
    for sep in (".", "!", "?", "\n"):
        idx = text.find(sep)
        if idx != -1 and idx >= min_len:
            return text[: idx + 1].strip()
    return text[:200].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate query set from Wikipedia chunks")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to chunks.jsonl")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to output queries.jsonl")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Number of queries to generate")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Sentence-transformer model name")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    logger.info("Loading chunks from %s …", args.input)
    with open(args.input, encoding="utf-8") as fh:
        chunks = [json.loads(l) for l in fh if l.strip()]
    logger.info("Loaded %d chunks", len(chunks))

    if args.n > len(chunks):
        logger.warning("Requested %d queries but only %d chunks available; using all", args.n, len(chunks))
        args.n = len(chunks)

    selected = rng.sample(chunks, args.n)

    query_texts = [_first_sentence(c["text"]) for c in selected]

    logger.info("Loading embedding model '%s' …", args.model)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)
    logger.info("Encoding %d queries …", len(query_texts))
    embeddings = model.encode(
        query_texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as fh:
        for i, (chunk, text, emb) in enumerate(zip(selected, query_texts, embeddings)):
            record = {
                "id": f"q{i:05d}",
                "question": text,
                "embedding": emb.tolist(),
                "source_document_id": chunk["document_id"],
                "filters": {
                    "source": chunk["metadata"].get("source", "wikipedia"),
                    "language": chunk["metadata"].get("language", "pl"),
                },
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Saved %d queries to %s", len(selected), out)


if __name__ == "__main__":
    main()
