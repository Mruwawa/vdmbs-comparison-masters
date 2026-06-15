"""Text chunking utilities."""

from __future__ import annotations


def chunk_text(
    text: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[str]:
    """Split *text* into overlapping chunks of at most *max_chars* characters.

    The overlap ensures that context is not lost at chunk boundaries.
    This is a simple, deterministic implementation suitable as a baseline;
    replace with a smarter splitter when needed.
    """
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    step = max_chars - overlap_chars
    if step <= 0:
        raise ValueError("overlap_chars must be smaller than max_chars")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step

    return chunks
