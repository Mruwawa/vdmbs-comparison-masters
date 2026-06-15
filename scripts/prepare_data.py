"""Prepare raw documents: clean text, chunk, add metadata, save to JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.data.chunker import chunk_text
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_OUTPUT = "data/processed/chunks.jsonl"


def prepare(
    raw_dir: str,
    output_path: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> None:
    """Read all .txt files from *raw_dir*, chunk them, and write JSONL to *output_path*."""
    raw = Path(raw_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(raw.glob("**/*.txt"))
    if not files:
        logger.warning("No .txt files found in %s", raw_dir)
        return

    total_chunks = 0
    with open(out, "w", encoding="utf-8") as fh:
        for file in files:
            text = file.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            chunks = chunk_text(text, max_chars=max_chars, overlap_chars=overlap_chars)
            for i, chunk in enumerate(chunks):
                record = {
                    "document_id": file.stem,
                    "chunk_index": i,
                    "text": chunk,
                    "metadata": {
                        "source": "manual",
                        "language": "pl",
                        "document_type": "text",
                        "section": f"{file.stem}_chunk_{i}",
                        "document_id": file.stem,
                    },
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

    logger.info("Wrote %d chunks to %s", total_chunks, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare raw documents into chunks")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=150)
    args = parser.parse_args()

    prepare(
        raw_dir=args.raw_dir,
        output_path=args.output,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )


if __name__ == "__main__":
    main()
