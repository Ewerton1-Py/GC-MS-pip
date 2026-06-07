"""Tests for chunker.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from app.chunking.chunker import chunk_section, TextChunk
from app.ingestion.section_detector import DetectedSection


def _make_section(name: str, text: str, subsections=None) -> DetectedSection:
    return DetectedSection(
        name=name,
        start_char=0,
        end_char=len(text),
        text=text,
        subsections=subsections or [],
    )


def test_chunk_short_section():
    text = "Short paragraph.\n\nAnother short paragraph."
    sec = _make_section("Results", text)
    chunks = chunk_section(sec, paper_id=1, section_id=1, paper_filename="test.pdf")
    assert len(chunks) == 1
    assert chunks[0].section_name == "Results"
    assert chunks[0].paper_filename == "test.pdf"


def test_chunk_large_section_splits():
    para = "Word " * 200  # ~1000 chars per paragraph
    text = "\n\n".join([para] * 6)  # ~6000 chars total
    sec = _make_section("Results", text)
    chunks = chunk_section(
        sec, paper_id=1, section_id=1,
        paper_filename="test.pdf", max_chunk_size=2000
    )
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.text) <= 2000 + 200  # allow one paragraph overflow


def test_chunk_uses_subsections():
    sub1 = DetectedSection("3.1 Aldehydes", 0, 100, "Aldehyde text " * 20)
    sub2 = DetectedSection("3.2 Ketones", 100, 200, "Ketone text " * 20)
    sec = _make_section("Results", "ignored", subsections=[sub1, sub2])
    chunks = chunk_section(sec, paper_id=1, section_id=1, paper_filename="test.pdf")
    subs = [c.subsection_name for c in chunks]
    assert any("Aldehydes" in (s or "") for s in subs)
    assert any("Ketones" in (s or "") for s in subs)


def test_source_trace_fields():
    sec = _make_section("Discussion", "Some discussion text.\n\nMore text.")
    chunks = chunk_section(sec, paper_id=5, section_id=9, paper_filename="paper.pdf")
    trace = chunks[0].source_trace
    assert trace["paper_filename"] == "paper.pdf"
    assert trace["section"] == "Discussion"
    assert "chunk_index" in trace
    assert "excerpt" in trace


def test_chunk_index_sequential():
    para = "Paragraph content. " * 100
    text = "\n\n".join([para] * 5)
    sec = _make_section("Results", text)
    chunks = chunk_section(
        sec, paper_id=1, section_id=1,
        paper_filename="test.pdf", max_chunk_size=1000
    )
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_empty_section_returns_no_chunks():
    sec = _make_section("References", "   ")
    chunks = chunk_section(sec, paper_id=1, section_id=1, paper_filename="test.pdf")
    assert chunks == []
