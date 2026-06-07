"""
Tests for structured_extractor.py (MVP: regex-only, no LLM required).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from app.database.db import Database
from app.database.models import Chunk, Paper, Section
from app.extraction.structured_extractor import StructuredExtractor


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "test.db"))


def _seed(db: Database):
    """Insert one paper → section → chunk and return their IDs."""
    paper_id = db.insert_paper(Paper(
        filename="test.pdf", path="/tmp/test.pdf",
        raw_text="GC-MS detected formaldehyde at 12 ppb in Murchison.",
        page_count=5, title="Test Paper",
    ))
    section_id = db.insert_section(Section(
        paper_id=paper_id, section_name="Results",
        start_char=0, end_char=100,
        text="GC-MS detected formaldehyde at 12 ppb.",
    ))
    chunk_id = db.insert_chunk(Chunk(
        paper_id=paper_id, section_id=section_id,
        chunk_index=0,
        text="GC-MS detected formaldehyde at 12 ppb in Murchison.",
        source_trace=json.dumps({
            "paper_filename": "test.pdf", "section": "Results",
            "subsection": None, "chunk_index": 0,
            "excerpt": "GC-MS detected formaldehyde",
        }),
    ))
    return paper_id, section_id, chunk_id


# ── extract_chunk ─────────────────────────────────────────────────────────────

def test_extract_chunk_returns_success(db):
    _, _, chunk_id = _seed(db)
    ext = StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="GC-MS detected formaldehyde at 12 ppb in Murchison.",
        source_trace={"section": "Results", "chunk_index": 0},
    )
    assert ext.status == "success"
    assert ext.id is not None


def test_extract_chunk_persisted(db):
    _, _, chunk_id = _seed(db)
    StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="GC-MS detected formaldehyde at 12 ppb.",
        source_trace={},
    )
    saved = db.get_extraction_for_chunk(chunk_id)
    assert saved is not None
    assert saved.status == "success"
    assert saved.model_name == "regex"


def test_extract_chunk_json_has_expected_keys(db):
    _, _, chunk_id = _seed(db)
    ext = StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="GC-MS detected formaldehyde at 12 ppb.",
        source_trace={},
    )
    data = json.loads(ext.json_output)
    for key in ("analytical_methods", "compounds", "isotope_systems",
                "quantitative_values", "meteorites"):
        assert key in data, f"Missing key: {key}"


def test_extract_chunk_detects_gcms(db):
    _, _, chunk_id = _seed(db)
    ext = StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="Carbonyl compounds were analysed by GC-MS.",
        source_trace={},
    )
    data = json.loads(ext.json_output)
    assert "GC-MS" in data.get("analytical_methods", [])


def test_extract_chunk_detects_meteorite(db):
    _, _, chunk_id = _seed(db)
    ext = StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="The Murchison meteorite was extracted with solvent extraction.",
        source_trace={},
    )
    data = json.loads(ext.json_output)
    assert "Murchison" in data.get("meteorites", [])


def test_extract_chunk_detects_isotopes(db):
    _, _, chunk_id = _seed(db)
    ext = StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="δ13C values were measured by GC-C-IRMS and reported vs. VPDB.",
        source_trace={},
    )
    data = json.loads(ext.json_output)
    assert any("13C" in iso or "δ13C" in iso for iso in data.get("isotope_systems", []))


# ── extract_paper ─────────────────────────────────────────────────────────────

def test_extract_paper_processes_priority_only(db):
    paper_id, _, chunk_id = _seed(db)

    # Add a non-priority section + chunk
    intro_id = db.insert_section(Section(
        paper_id=paper_id, section_name="Introduction",
        start_char=200, end_char=300, text="Background context.",
    ))
    db.insert_chunk(Chunk(
        paper_id=paper_id, section_id=intro_id,
        chunk_index=0, text="Background context.",
        source_trace=json.dumps({
            "paper_filename": "test.pdf", "section": "Introduction",
            "subsection": None, "chunk_index": 0, "excerpt": "Background",
        }),
    ))

    results = StructuredExtractor(db).extract_paper(paper_id, priority_only=True)
    # Only the Results chunk is priority
    assert len(results) == 1
    assert results[0].status == "success"


def test_extract_paper_falls_back_to_all_when_no_priority(db):
    paper_id = db.insert_paper(Paper(
        filename="intro_only.pdf", path="/tmp/x.pdf",
        raw_text="Intro text", page_count=1,
    ))
    intro_id = db.insert_section(Section(
        paper_id=paper_id, section_name="Introduction",
        start_char=0, end_char=50, text="Just an intro.",
    ))
    db.insert_chunk(Chunk(
        paper_id=paper_id, section_id=intro_id,
        chunk_index=0, text="Just an intro.",
        source_trace=json.dumps({
            "paper_filename": "intro_only.pdf", "section": "Introduction",
            "subsection": None, "chunk_index": 0, "excerpt": "intro",
        }),
    ))

    results = StructuredExtractor(db).extract_paper(paper_id, priority_only=True)
    # Falls back to all chunks because no priority section found
    assert len(results) == 1


# ── matrix rows ───────────────────────────────────────────────────────────────

def test_matrix_rows_populated_after_extraction(db):
    paper_id, _, chunk_id = _seed(db)
    StructuredExtractor(db).extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="GC-MS detected formaldehyde in Murchison at 12 ppb.",
        source_trace={
            "paper_filename": "test.pdf", "section": "Results",
            "subsection": None, "chunk_index": 0,
        },
    )
    rows = db.get_all_matrix_rows()
    assert len(rows) == 1
    assert rows[0]["paper"] == "test.pdf"
    assert rows[0]["section"] == "Results"
    assert isinstance(rows[0]["analytical_method"], str)
