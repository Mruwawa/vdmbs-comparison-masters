"""Generate 200 LLM-based queries for J2 (semantic precision evaluation).

For each sampled chunk, an LLM is prompted to produce a natural-language
question in Polish that can be answered from the chunk's text. The resulting
queries are embedded with the same model used during data preparation.

Each record saved to the output JSONL contains all metadata required for
computing semantic precision ground truth (chunks from the same document = relevant).

Usage
-----
  python scripts/generate_queries_j2.py
  python scripts/generate_queries_j2.py --n 200 --output data/queries/queries_j2.jsonl
  python scripts/generate_queries_j2.py --n 5  --output data/queries/queries_j2_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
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

from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)

DEFAULT_INPUT = "data/processed/chunks_10k.jsonl"
DEFAULT_OUTPUT = "data/queries/queries_j2.jsonl"
DEFAULT_N = 200
DEFAULT_LLM_MODEL = "gpt-5.4-mini"
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED = 42
DEFAULT_MAX_PER_DOC = 2

_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_S = 2.0


QUERY_GEN_PROMPT = """\
Jesteś asystentem przygotowującym dane testowe dla systemu wyszukiwania semantycznego.

Na podstawie poniższego fragmentu tekstu sformułuj jedno konkretne pytanie w języku polskim, \
na które można odpowiedzieć korzystając wyłącznie z informacji zawartych w tym fragmencie. \
Pytanie powinno brzmieć naturalnie, jakby zadała je osoba szukająca informacji na ten temat. \
Nie zaczynaj pytania od słów „Fragment" ani „Tekst".

Fragment tekstu:
{chunk}

Zwróć odpowiedź wyłącznie w formacie JSON:
{{
  "question": "treść pytania"
}}
"""



def _call_llm(prompt: str, model: str, api_key: str | None) -> str:
    from openai import OpenAI, RateLimitError, APIStatusError

    client = OpenAI(api_key=api_key)
    last_exc: Exception | None = None
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_completion_tokens=256,
            )
            return response.choices[0].message.content or ""
        except RateLimitError as exc:
            last_exc = exc
            wait = _RETRY_BACKOFF_S * (2 ** attempt)
            logger.warning("Rate limit, retrying in %.1fs (%d/%d)", wait, attempt + 1, _RETRY_ATTEMPTS)
            time.sleep(wait)
        except APIStatusError as exc:
            if exc.status_code >= 500:
                last_exc = exc
                wait = _RETRY_BACKOFF_S * (2 ** attempt)
                logger.warning("Server error %d, retrying in %.1fs", exc.status_code, wait)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"LLM call failed after {_RETRY_ATTEMPTS} attempts") from last_exc


def _parse_question(raw: str) -> str | None:
    """Extract the question string from the LLM JSON response."""
    try:
        parsed = json.loads(raw.strip())
        return str(parsed.get("question", "")).strip() or None
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            try:
                parsed = json.loads(raw[start:end])
                return str(parsed.get("question", "")).strip() or None
            except json.JSONDecodeError:
                pass
    return None



def _sample_chunks(
    chunks: list[dict],
    n: int,
    max_per_doc: int,
    rng: random.Random,
) -> list[dict]:
    """Return *n* chunks with at most *max_per_doc* per document for topic diversity."""
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["document_id"], []).append(c)

    candidates: list[dict] = []
    for doc_chunks in by_doc.values():
        candidates.extend(rng.sample(doc_chunks, min(max_per_doc, len(doc_chunks))))

    if len(candidates) < n:
        logger.warning(
            "Only %d candidate chunks available after max_per_doc=%d filter (requested %d). "
            "Using all candidates.",
            len(candidates), max_per_doc, n,
        )
        return candidates

    return rng.sample(candidates, n)



def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LLM-based queries for J2")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Chunks JSONL file")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output queries JSONL file")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Number of queries to generate")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help="OpenAI model for generation")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Sentence-transformer model")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Embedding batch size")
    parser.add_argument("--max-per-doc", type=int, default=DEFAULT_MAX_PER_DOC,
                        help="Max queries sampled from a single document (diversity)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    rng = random.Random(args.seed)

    logger.info("Loading chunks from %s …", args.input)
    with open(args.input, encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]
    n_docs = len({c["document_id"] for c in chunks})
    logger.info("Loaded %d chunks from %d documents", len(chunks), n_docs)

    selected = _sample_chunks(chunks, args.n, args.max_per_doc, rng)
    logger.info(
        "Sampled %d chunks (max_per_doc=%d, covering %d documents)",
        len(selected),
        args.max_per_doc,
        len({c["document_id"] for c in selected}),
    )

    logger.info("Generating questions with model '%s' …", args.model)
    questions: list[str] = []
    errors = 0

    for i, chunk in enumerate(selected):
        prompt = QUERY_GEN_PROMPT.format(chunk=chunk["text"][:1500])
        try:
            raw = _call_llm(prompt, args.model, api_key)
            question = _parse_question(raw)
            if not question:
                logger.warning(
                    "[%d/%d] Could not parse question for chunk %s — using fallback",
                    i + 1, len(selected), chunk["id"],
                )
                question = chunk["text"][:120].strip()
                errors += 1
        except Exception as exc:
            logger.error("[%d/%d] LLM error for chunk %s: %s", i + 1, len(selected), chunk["id"], exc)
            question = chunk["text"][:120].strip()
            errors += 1

        questions.append(question)

        if (i + 1) % 20 == 0 or (i + 1) == len(selected):
            logger.info(
                "Progress: %d/%d questions generated (errors: %d)",
                i + 1, len(selected), errors,
            )

    logger.info("LLM generation complete. Errors: %d / %d", errors, len(selected))

    logger.info("Loading embedding model '%s' …", args.embed_model)
    from sentence_transformers import SentenceTransformer

    embed_model = SentenceTransformer(args.embed_model)
    logger.info("Encoding %d questions …", len(questions))
    embeddings = embed_model.encode(
        questions,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as fh:
        for i, (chunk, question, emb) in enumerate(zip(selected, questions, embeddings)):
            record = {
                "id": f"j2_{i:05d}",
                "question": question,
                "embedding": emb.tolist(),
                "source_chunk_id": str(chunk["id"]),
                "source_chunk_index": chunk.get("chunk_index"),
                "source_document_id": chunk["document_id"],
                "source_chunk_text": chunk["text"][:500],
                "metadata": {
                    "title": chunk["metadata"].get("title", chunk["document_id"]),
                    "category": chunk["metadata"].get("category", ""),
                    "source": chunk["metadata"].get("source", "wikipedia"),
                    "language": chunk["metadata"].get("language", "pl"),
                },
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Saved %d queries to %s", len(selected), out)
    if errors:
        logger.warning("%d queries used fallback text (LLM failed) — review before use", errors)


if __name__ == "__main__":
    main()
