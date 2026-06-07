"""Tests for structured_extractor.py (uses mock mode)."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from app.database.db import Database
from app.database.models import Chunk, Paper, Section
from app.extraction.structured_extractor import StructuredExtractor
from app.llm.local_model_client import OllamaClient
from app.utils.config import get_config, reset_config


@pytest.fixture
def tmp_db(tmp_path):
    db_path = str(tmp_path / "test.db")
    return Database(db_path)


@pytest.fixture
def mock_client():
    return OllamaClient(mock_mode=True)


def _insert_test_data(db: Database):
    paper = Paper(
        filename="test.pdf", path="/tmp/test.pdf",
        raw_text="Full text", page_count=5, title="Test Paper"
    )
    paper_id = db.insert_paper(paper)

    section = Section(
        paper_id=paper_id, section_name="Results",
        start_char=0, end_char=100, text="GC-MS detected formaldehyde."
    )
    section_id = db.insert_section(section)

    chunk = Chunk(
        paper_id=paper_id, section_id=section_id,
        chunk_index=0, text="GC-MS detected formaldehyde at 12 ppb.",
        source_trace=json.dumps({
            "paper_filename": "test.pdf",
            "section": "Results",
            "subsection": None,
            "chunk_index": 0,
            "excerpt": "GC-MS detected formaldehyde",
        }),
    )
    chunk_id = db.insert_chunk(chunk)
    return paper_id, section_id, chunk_id


def test_extract_chunk_success(tmp_db, mock_client):
    paper_id, _, chunk_id = _insert_test_data(tmp_db)
    extractor = StructuredExtractor(tmp_db, mock_client)
    extraction = extractor.extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="GC-MS detected formaldehyde at 12 ppb.",
        source_trace={"paper_filename": "test.pdf", "section": "Results",
                      "subsection": None, "chunk_index": 0},
    )
    assert extraction.status == "success"
    assert extraction.id is not None
    data = json.loads(extraction.json_output)
    assert "main_result" in data
    assert "analytical_method" in data


def test_extract_paper_priority_only(tmp_db, mock_client):
    paper_id, section_id, chunk_id = _insert_test_data(tmp_db)
    # Add a non-priority chunk
    intro_section = Section(
        paper_id=paper_id, section_name="Introduction",
        start_char=100, end_char=200, text="Some intro"
    )
    intro_id = tmp_db.insert_section(intro_section)
    intro_chunk = Chunk(
        paper_id=paper_id, section_id=intro_id,
        chunk_index=0, text="Introduction text.",
        source_trace=json.dumps({"paper_filename": "test.pdf",
                                  "section": "Introduction", "subsection": None,
                                  "chunk_index": 0, "excerpt": "intro"}),
    )
    tmp_db.insert_chunk(intro_chunk)

    extractor = StructuredExtractor(tmp_db, mock_client)
    results = extractor.extract_paper(paper_id, priority_only=True)
    # Only Results chunk should be processed (Introduction not in priority)
    assert len(results) == 1


def test_extraction_saved_to_db(tmp_db, mock_client):
    paper_id, _, chunk_id = _insert_test_data(tmp_db)
    extractor = StructuredExtractor(tmp_db, mock_client)
    extractor.extract_chunk(
        chunk_db_id=chunk_id,
        chunk_text="Test text",
        source_trace={"paper_filename": "test.pdf", "section": "Results",
                      "subsection": None, "chunk_index": 0},
    )
    ext = tmp_db.get_extraction_for_chunk(chunk_id)
    assert ext is not None
    assert ext.status == "success"


def test_validator_requires_keys():
    from app.llm.validators import validate_extraction_json
    ok, parsed, err = validate_extraction_json('{"key": "value"}')
    assert not ok
    assert "Missing keys" in err


def test_validator_accepts_valid_json():
    from app.llm.validators import validate_extraction_json
    valid = {
        "what_was_measured": "formaldehyde",
        "sample_or_material": "Murchison",
        "analytical_method": "GC-MS",
        "main_result": "12 ppb",
        "authors_interpretation": "abiotic",
        "limitations_or_uncertainties": "none",
        "useful_for_my_manuscript": "yes",
        "risk_of_overinterpretation": "low",
        "important_terms": [],
        "compounds": [],
        "meteorites_or_samples": [],
        "isotope_systems": [],
        "quantitative_values": [],
        "evidence_sentences": [],
    }
    ok, parsed, err = validate_extraction_json(json.dumps(valid))
    assert ok
    assert parsed is not None
