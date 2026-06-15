"""Unit tests for Wikipedia parser helpers — no dump file required."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from scripts.parse_wikipedia import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_ARTICLE_LENGTH,
    DEFAULT_OVERLAP_CHARS,
    clean_wikitext,
    parse_dump,
    sanitize_document_id,
)




def test_sanitize_spaces_to_underscores() -> None:
    assert sanitize_document_id("Jan Kowalski") == "Jan_Kowalski"


def test_sanitize_removes_special_chars() -> None:
    result = sanitize_document_id("Zygmunt III Waza (król)")
    assert "(" not in result
    assert ")" not in result


def test_sanitize_preserves_polish_chars() -> None:
    result = sanitize_document_id("Łódź")
    assert "Łódź" in result


def test_sanitize_truncates_long_titles() -> None:
    long_title = "A" * 300
    assert len(sanitize_document_id(long_title)) <= 200



mwparserfromhell = pytest.importorskip(
    "mwparserfromhell",
    reason="mwparserfromhell not installed — run: pip install mwparserfromhell",
)


def test_clean_removes_template() -> None:
    raw = "{{Inne znaczenia|Warszawa (ujednoznacznienie)}}\nWarszawa to miasto."
    result = clean_wikitext(raw)
    assert "{{" not in result
    assert "Warszawa to miasto" in result


def test_clean_removes_wiki_links() -> None:
    raw = "[[Kraków]] jest miastem w [[Polska|Polsce]]."
    result = clean_wikitext(raw)
    assert "[[" not in result
    assert "Kraków" in result
    assert "jest miastem" in result


def test_clean_removes_section_headers() -> None:
    raw = "== Historia ==\nMiasto powstało w XII wieku."
    result = clean_wikitext(raw)
    assert "==" not in result
    assert "Miasto powstało" in result


def test_clean_empty_input() -> None:
    assert clean_wikitext("") == ""


def test_clean_plain_text_unchanged() -> None:
    raw = "To jest zwykły tekst bez znaczników wiki."
    result = clean_wikitext(raw)
    assert "zwykły tekst" in result


def test_clean_removes_html_tags() -> None:
    raw = "Tekst z <ref>przypisem</ref> i <br/> złamaniem."
    result = clean_wikitext(raw)
    assert "<ref>" not in result
    assert "<br" not in result


def test_clean_unicode_normalization() -> None:
    raw = "Pola\u0301 (NFC: Polá)"
    result = clean_wikitext(raw)
    assert result




def _make_fake_article_iterator(articles: list[tuple[str, str]]):
    """Return a callable that patches iter_articles with pre-baked data."""
    def _iter(_path):
        yield from articles
    return _iter


def test_parse_dump_produces_correct_record_shape(tmp_path: Path, monkeypatch) -> None:
    """parse_dump should write valid JSONL records even with minimal wikitext."""
    import scripts.parse_wikipedia as wp

    fake_articles = [
        ("Test Article", "To jest treść artykułu testowego. " * 30),
    ]
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles))

    out = tmp_path / "chunks.jsonl"
    n = wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=50,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=100,
        append=False,
    )

    assert n > 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == n

    rec = json.loads(lines[0])
    assert rec["document_id"] == "Test_Article"
    assert rec["chunk_index"] == 0
    assert "text" in rec
    assert rec["metadata"]["source"] == "wikipedia"
    assert rec["metadata"]["language"] == "pl"
    assert rec["metadata"]["document_type"] == "article"
    assert rec["metadata"]["title"] == "Test Article"


def test_parse_dump_respects_max_chunks(tmp_path: Path, monkeypatch) -> None:
    import scripts.parse_wikipedia as wp

    long_text = "Treść artykułu. " * 200
    fake_articles = [("Long Article", long_text)] * 10
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles))

    out = tmp_path / "chunks.jsonl"
    n = wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=5,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=100,
        append=False,
    )

    assert n == 5
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5


def test_parse_dump_skips_short_articles(tmp_path: Path, monkeypatch) -> None:
    import scripts.parse_wikipedia as wp

    fake_articles = [
        ("Stub", "Krótki stub."),
        ("Real Article", "Treść rzeczywistego artykułu. " * 30),
    ]
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles))

    out = tmp_path / "chunks.jsonl"
    n = wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=50,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=200,
        append=False,
    )

    assert n > 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        rec = json.loads(line)
        assert rec["document_id"] != "Stub"


def test_parse_dump_append_mode(tmp_path: Path, monkeypatch) -> None:
    import scripts.parse_wikipedia as wp

    text = "Treść artykułu dopisywanego. " * 30
    fake_articles = [("Article A", text)]
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles))

    out = tmp_path / "chunks.jsonl"

    n1 = wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=3,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=100,
        append=False,
    )

    fake_articles2 = [("Article B", text)]
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles2))
    n2 = wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=3,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=100,
        append=True,
    )

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == n1 + n2


def test_chunk_ids_are_sequential(tmp_path: Path, monkeypatch) -> None:
    import scripts.parse_wikipedia as wp

    text = "Treść artykułu. " * 200
    fake_articles = [("Artykuł Pierwszy", text), ("Artykuł Drugi", text)]
    monkeypatch.setattr(wp, "iter_articles", _make_fake_article_iterator(fake_articles))

    out = tmp_path / "chunks.jsonl"
    wp.parse_dump(
        dump_path="fake.xml.bz2",
        output_path=out,
        max_chunks=20,
        max_chars=DEFAULT_MAX_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
        min_article_length=100,
        append=False,
    )

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    ids = [json.loads(l)["id"] for l in lines]
    assert ids == list(range(len(ids)))
