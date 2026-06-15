"""Parse a Polish Wikipedia XML dump and produce chunks.jsonl.

Streams the compressed dump article by article — does NOT load the whole file
into memory. Stops after collecting --max-chunks chunks.

Examples
--------
  python scripts/parse_wikipedia.py --max-chunks 10000
  python scripts/parse_wikipedia.py --max-chunks 100000 --output data/processed/chunks_100k.jsonl
  python scripts/parse_wikipedia.py --max-chunks 100000 --append
"""

from __future__ import annotations

import argparse
import bz2
import json
import re
import sys
import unicodedata
from pathlib import Path

_RE_CATEGORY = re.compile(r'\[\[Kategoria:([^\]|]+)', re.IGNORECASE)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.data.chunker import chunk_text
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


DEFAULT_DUMP = "../data/raw/plwiki-latest-pages-articles.xml.bz2"
DEFAULT_OUTPUT = "../data/processed/chunks.jsonl"
DEFAULT_MAX_CHUNKS = 10_000
DEFAULT_MAX_CHARS = 1_200
DEFAULT_OVERLAP_CHARS = 150
DEFAULT_MIN_ARTICLE_LENGTH = 500


_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
_RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_RE_SECTION_HEADER = re.compile(r"^={2,}.*?={2,}\s*$", re.MULTILINE)
_RE_HTML_TAG = re.compile(r"<[^>]+>")


def clean_wikitext(raw: str) -> str:
    """Strip wikitext markup and return plain prose.

    Uses mwparserfromhell to remove templates, links, tables and inline
    markup, then applies additional regex cleanup.
    """
    import mwparserfromhell

    parsed = mwparserfromhell.parse(raw)
    text = parsed.strip_code(
        normalize=True,
        collapse=True,
        keep_template_params=False,
    )

    text = _RE_HTML_TAG.sub(" ", text)
    text = _RE_SECTION_HEADER.sub("\n", text)
    text = unicodedata.normalize("NFC", text)
    text = _RE_MULTI_NEWLINE.sub("\n\n", text)
    text = _RE_MULTI_SPACE.sub(" ", text)

    return text.strip()


def sanitize_document_id(title: str) -> str:
    """Convert an article title to a safe document_id.

    Spaces → underscores, removes characters unsafe for Redis keys.
    """
    doc_id = title.replace(" ", "_")
    doc_id = re.sub(r"[^\w\-.]", "", doc_id, flags=re.UNICODE)
    return doc_id[:200]




def extract_categories(wikitext: str) -> str:
    """Return all [[Kategoria:X]] values found in *wikitext* as a comma-separated string."""
    cats = _RE_CATEGORY.findall(wikitext)
    seen: set[str] = set()
    result: list[str] = []
    for c in cats:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            result.append(c)
    return "|".join(result)


def iter_articles(dump_path: str | Path):
    """Yield (title, wikitext) for every main-namespace article in the dump.

    Skips redirects and non-article namespaces (categories, templates, etc.).
    Streams the bz2 file without fully decompressing it into RAM.
    """
    import mwxml

    path = str(dump_path)
    with bz2.open(path, "rb") as fh:
        dump = mwxml.Dump.from_file(fh)
        for page in dump.pages:
            if page.namespace != 0:
                continue
            for revision in page:
                if revision.text is None:
                    break
                text_start = revision.text.lstrip()
                if text_start.lower().startswith("#redirect") or text_start.lower().startswith("#przekierowanie"):
                    break
                yield page.title, revision.text
                break


def parse_dump(
    dump_path: str | Path,
    output_path: str | Path,
    max_chunks: int,
    max_chars: int,
    overlap_chars: int,
    min_article_length: int,
    append: bool,
) -> int:
    """Stream the dump, chunk articles and write JSONL.

    Returns the total number of chunks written.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"
    total_chunks = 0
    articles_processed = 0
    articles_skipped = 0

    log_every = 1_000

    with open(out, mode, encoding="utf-8") as fh:
        for title, raw_wikitext in iter_articles(dump_path):
            if total_chunks >= max_chunks:
                break

            try:
                category = extract_categories(raw_wikitext)
                clean = clean_wikitext(raw_wikitext)
            except Exception as exc:
                logger.debug("Skipping '%s' — wikitext parse error: %s", title, exc)
                articles_skipped += 1
                continue

            if len(clean) < min_article_length:
                articles_skipped += 1
                continue

            doc_id = sanitize_document_id(title)
            chunks = chunk_text(clean, max_chars=max_chars, overlap_chars=overlap_chars)

            for i, chunk in enumerate(chunks):
                if total_chunks >= max_chunks:
                    break
                chunk = chunk.strip()
                if not chunk:
                    continue
                record = {
                    "id": total_chunks,
                    "document_id": doc_id,
                    "chunk_index": i,
                    "text": chunk,
                    "metadata": {
                        "source": "wikipedia",
                        "language": "pl",
                        "document_type": "article",
                        "section": doc_id,
                        "document_id": doc_id,
                        "title": title,
                        "category": category,
                    },
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

                if total_chunks % log_every == 0:
                    logger.info(
                        "Progress: %d chunks from %d articles (skipped %d)",
                        total_chunks,
                        articles_processed + 1,
                        articles_skipped,
                    )

            articles_processed += 1

    logger.info(
        "Done: %d chunks written from %d articles (%d skipped) → %s",
        total_chunks,
        articles_processed,
        articles_skipped,
        out,
    )
    return total_chunks




def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse Polish Wikipedia dump → chunks.jsonl",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dump",
        default=DEFAULT_DUMP,
        help="Path to plwiki *.xml.bz2 dump file",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output JSONL file",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=DEFAULT_MAX_CHUNKS,
        help="Stop after writing this many chunks (10000 for testing, 100000 for benchmark)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters per chunk",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help="Overlap between consecutive chunks",
    )
    parser.add_argument(
        "--min-article-length",
        type=int,
        default=DEFAULT_MIN_ARTICLE_LENGTH,
        help="Skip articles shorter than this after cleaning (stubs, redirects)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output file instead of overwriting",
    )
    args = parser.parse_args()

    dump_path = Path(args.dump)
    if not dump_path.exists():
        logger.error("Dump file not found: %s", dump_path)
        sys.exit(1)

    logger.info("Dump:       %s (%.1f GB)", dump_path, dump_path.stat().st_size / 1e9)
    logger.info("Output:     %s", args.output)
    logger.info("Max chunks: %d", args.max_chunks)
    logger.info("Chunk size: %d chars, overlap %d chars", args.max_chars, args.overlap_chars)
    logger.info("Min article length: %d chars", args.min_article_length)

    parse_dump(
        dump_path=dump_path,
        output_path=args.output,
        max_chunks=args.max_chunks,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        min_article_length=args.min_article_length,
        append=args.append,
    )


if __name__ == "__main__":
    main()
