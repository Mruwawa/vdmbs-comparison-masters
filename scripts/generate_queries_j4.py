"""Interactively collect human-written queries for J4/J5 evaluation.

For each sampled chunk the script displays the article title, chunk text
and some context, then prompts the user to write a natural-language question.

Features
--------
- Saves progress after every accepted question — safe to Ctrl+C and resume.
- Resume mode: re-reads an existing draft file and skips already-done chunks.
- At the end (or on quit) embeds all collected questions and writes final JSONL.
- Shows all chunks from the same article as surrounding context.

Output JSONL record
-------------------
{
  "id":                  "j4_00042",
  "question":            "...",
  "embedding":           [...],
  "source_chunk_id":     "1234",
  "source_chunk_index":  3,
  "source_document_id":  "Nicola_Tesla",
  "source_chunk_text":   "...",
  "all_doc_chunk_ids":   ["1230", "1231", ...],
  "metadata": {
    "title": "...",
    "category": "...",
    "source": "wikipedia",
    "language": "pl"
  }
}

Ground truth for J4/J5
-----------------------
  relevant = all chunks where document_id == source_document_id

Usage
-----
  python scripts/generate_queries_j4.py
  python scripts/generate_queries_j4.py --n 50 --output data/queries/queries_j4.jsonl
  python scripts/generate_queries_j4.py --resume
  python scripts/generate_queries_j4.py --embed-only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_INPUT = "data/processed/chunks_10k.jsonl"
DEFAULT_OUTPUT = "data/queries/queries_j4.jsonl"
DEFAULT_DRAFT = "data/queries/queries_j4_draft.jsonl"
DEFAULT_N = 50
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED = 42
DEFAULT_MAX_PER_DOC = 1



_SEP = "=" * 72
_SUB = "-" * 72
_COL_WIDTH = 70


def _wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(text, width=_COL_WIDTH, initial_indent=indent, subsequent_indent=indent)


def _show_chunk(chunk: dict, doc_chunks: list[dict], current: int, total: int) -> None:
    """Print the chunk context to the terminal."""
    meta = chunk.get("metadata", {})
    title = meta.get("title") or chunk.get("document_id", "?")
    category = meta.get("category", "")
    chunk_idx = chunk.get("chunk_index", "?")
    n_chunks = len(doc_chunks)

    print()
    print(_SEP)
    print(f"  Pytanie {current}/{total}   |   Artykuł: {title}   |   Chunk {chunk_idx + 1}/{n_chunks}")
    if category:
        first_cat = category.split("|")[0].strip()
        print(f"  Kategoria: {first_cat}")
    print(_SUB)

    if chunk_idx > 0:
        prev = next((c for c in doc_chunks if c.get("chunk_index") == chunk_idx - 1), None)
        if prev:
            print("\n  [poprzedni fragment]")
            print(_wrap(prev["text"][:400]))
            print()

    print("  *** FRAGMENT ŹRÓDŁOWY ***")
    print(_wrap(chunk["text"]))

    nxt = next((c for c in doc_chunks if c.get("chunk_index") == chunk_idx + 1), None)
    if nxt:
        print("\n  [następny fragment]")
        print(_wrap(nxt["text"][:400]))

    print()
    print(_SUB)



def _sample_chunks(
    chunks: list[dict],
    n: int,
    max_per_doc: int,
    rng: random.Random,
    exclude_chunk_ids: set[str],
) -> list[dict]:
    """Return up to *n* chunks, skipping already-collected ones."""
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        if str(c["id"]) not in exclude_chunk_ids:
            by_doc.setdefault(c["document_id"], []).append(c)

    candidates: list[dict] = []
    for doc_chunks in by_doc.values():
        candidates.extend(rng.sample(doc_chunks, min(max_per_doc, len(doc_chunks))))

    rng.shuffle(candidates)

    if len(candidates) < n:
        logger.warning(
            "Only %d candidate chunks after exclusions (requested %d). Using all.",
            len(candidates), n,
        )
        return candidates

    return candidates[:n]



def _load_draft(path: Path) -> list[dict]:
    """Load previously saved draft records."""
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def _append_draft(path: Path, record: dict) -> None:
    """Append a single record to the draft file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")



def _collect(
    selected: list[dict],
    chunk_by_id: dict[str, dict],
    doc_chunks_map: dict[str, list[dict]],
    draft_path: Path,
    existing: list[dict],
    target_n: int,
) -> list[dict]:
    """Run the interactive Q&A loop. Returns list of collected draft records."""
    collected = list(existing)
    already_done_count = len(collected)

    if already_done_count:
        print(f"\nWznawiam sesję — już zebrano {already_done_count} pytań.")

    print("\nKomendy:")
    print("  [Enter]         — akceptuj pytanie")
    print("  s + [Enter]     — pomiń ten chunk (wybierz następny)")
    print("  q + [Enter]     — zakończ i zapisz dotychczasowe pytania")
    print()

    selected_iter = iter(selected)
    skipped_pool: list[dict] = []

    while len(collected) < target_n:
        chunk = next(selected_iter, None)
        if chunk is None:
            if skipped_pool:
                chunk = skipped_pool.pop(0)
            else:
                print("\n[INFO] Brak więcej chunków do wyboru. Sesja zakończona.")
                break

        current_num = len(collected) + 1
        doc_chunks = doc_chunks_map.get(chunk["document_id"], [chunk])
        _show_chunk(chunk, doc_chunks, current_num, target_n)

        while True:
            try:
                raw = input("  Twoje pytanie: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\n[INFO] Przerwano. Zapisuję dotychczasowe pytania…")
                return collected

            if raw.lower() == "q":
                print("\n[INFO] Zakończono. Zapisuję dotychczasowe pytania…")
                return collected

            if raw.lower() == "s" or raw == "":
                print("  → Pomijam ten chunk.\n")
                skipped_pool.append(chunk)
                break

            meta = chunk.get("metadata", {})
            all_doc_ids = [str(c["id"]) for c in doc_chunks]

            record = {
                "id": f"j4_{len(collected):05d}",
                "question": raw,
                "source_chunk_id": str(chunk["id"]),
                "source_chunk_index": chunk.get("chunk_index"),
                "source_document_id": chunk["document_id"],
                "source_chunk_text": chunk["text"][:500],
                "all_doc_chunk_ids": all_doc_ids,
                "metadata": {
                    "title": meta.get("title", chunk["document_id"]),
                    "category": meta.get("category", ""),
                    "source": meta.get("source", "wikipedia"),
                    "language": meta.get("language", "pl"),
                },
            }
            _append_draft(draft_path, record)
            collected.append(record)
            print(f"  ✓ Zapisano ({len(collected)}/{target_n})\n")
            break

    return collected



def _embed_and_save(records: list[dict], embed_model: str, batch_size: int, output: Path) -> None:
    if not records:
        logger.warning("Brak rekordów do zapisania.")
        return

    logger.info("Ładuję model embeddingów '%s' …", embed_model)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embed_model)
    questions = [r["question"] for r in records]
    logger.info("Embeddinguję %d pytań …", len(questions))
    embeddings = model.encode(
        questions,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        for record, emb in zip(records, embeddings):
            out_record = {**record, "embedding": emb.tolist()}
            fh.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    logger.info("Zapisano %d pytań do %s", len(records), output)



def main() -> None:
    parser = argparse.ArgumentParser(description="Interaktywna kolekcja zapytań J4/J5")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Plik chunks JSONL")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Plik wyjściowy JSONL (z embeddingami)")
    parser.add_argument("--draft", default=DEFAULT_DRAFT, help="Plik roboczy (bez embeddingów, do wznowienia)")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Liczba pytań do zebrania")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-per-doc", type=int, default=DEFAULT_MAX_PER_DOC,
                        help="Maks. pytań z jednego artykułu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true",
                        help="Wznów przerwana sesję z pliku draft")
    parser.add_argument("--embed-only", action="store_true",
                        help="Tylko embeddinguj istniejący draft i zapisz do output (bez interakcji)")
    args = parser.parse_args()

    draft_path = Path(args.draft)
    output_path = Path(args.output)
    rng = random.Random(args.seed)

    logger.info("Wczytuję chunki z %s …", args.input)
    with open(args.input, encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]

    chunk_by_id: dict[str, dict] = {str(c["id"]): c for c in chunks}

    doc_chunks_map: dict[str, list[dict]] = {}
    for c in chunks:
        doc_chunks_map.setdefault(c["document_id"], []).append(c)
    for doc_chunks in doc_chunks_map.values():
        doc_chunks.sort(key=lambda c: c.get("chunk_index", 0))

    n_docs = len(doc_chunks_map)
    logger.info("Wczytano %d chunków z %d artykułów", len(chunks), n_docs)

    existing = []
    if args.resume or args.embed_only:
        existing = _load_draft(draft_path)
        if existing:
            logger.info("Wczytano %d istniejących pytań z %s", len(existing), draft_path)
        elif args.resume:
            logger.info("Plik draft nie istnieje — zaczynam od nowa.")

    if args.embed_only:
        if not existing:
            logger.error("Brak danych w pliku draft: %s", draft_path)
            sys.exit(1)
        _embed_and_save(existing, args.embed_model, args.batch_size, output_path)
        return

    done_chunk_ids = {r["source_chunk_id"] for r in existing}
    remaining = args.n - len(existing)

    selected = _sample_chunks(chunks, remaining, args.max_per_doc, rng, done_chunk_ids)
    logger.info("Wylosowano %d chunków do zebrania pytań (potrzeba: %d)", len(selected), remaining)

    collected = _collect(
        selected=selected,
        chunk_by_id=chunk_by_id,
        doc_chunks_map=doc_chunks_map,
        draft_path=draft_path,
        existing=existing,
        target_n=args.n,
    )

    print(f"\nZebrano łącznie {len(collected)} pytań.")

    if not collected:
        print("Brak pytań do zapisania.")
        return

    print("\nEmbedduję pytania i zapisuję do pliku wynikowego…")
    _embed_and_save(collected, args.embed_model, args.batch_size, output_path)
    print(f"Gotowe! Plik: {output_path}")


if __name__ == "__main__":
    main()
