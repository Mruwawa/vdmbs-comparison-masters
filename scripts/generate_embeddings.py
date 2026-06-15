"""Generate embeddings for chunked documents and save to Parquet.

Usage
-----
  python scripts/generate_embeddings.py --mode mock
  python scripts/generate_embeddings.py --mode real --model <model-name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from vectordb_benchmark.data.embeddings import generate_embeddings
from vectordb_benchmark.data.loader import load_chunks
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_INPUT = "data/processed/chunks.jsonl"
DEFAULT_OUTPUT = "data/embeddings/documents.parquet"


def run(
    input_path: str,
    output_path: str,
    mode: Literal["real", "mock"],
    model_name: str,
    dimension: int,
    seed: int,
    batch_size: int,
) -> None:
    chunks = load_chunks(input_path)
    texts = [c["text"] for c in chunks]

    logger.info("Generating %s embeddings for %d texts (dim=%d)", mode, len(texts), dimension)
    vectors = generate_embeddings(
        texts,
        model_name=model_name,
        mode=mode,
        dimension=dimension,
        seed=seed,
        batch_size=batch_size,
    )

    rows = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        row = {
            "id": i,
            "document_id": chunk.get("document_id", f"doc_{i}"),
            "text": chunk["text"],
            "embedding": vec,
        }
        row.update(chunk.get("metadata", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Saved %d records to %s", len(df), out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate document embeddings")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=["real", "mock"],
        default="mock",
        help="'mock' for deterministic random vectors; 'real' for actual model inference",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        help="HuggingFace model id (default: paraphrase-multilingual-mpnet-base-v2, dim=768)",
    )
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    run(
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        model_name=args.model,
        dimension=args.dimension,
        seed=args.seed,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
