"""Tests for database CRUD operations."""

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from app.database.db import Database
from app.database.models import Chunk, Draft, Extraction, Paper, Section


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "test.db"))


def _paper(db: Database) -> int:
    p = Paper(
        filename="paper.pdf", path="/tmp/paper.pdf",
        raw_text="text", page_count=10, title="A Paper"
    )
    return db.insert_paper(p)


def _section(db: Database, paper_id: int) -> int:
    s = Section(
        paper_id=paper_id, section_name="Results",
        start_char=0, end_char=100, text="Results text."
    )
    return db.insert_section(s)


def _chunk(db: Database, paper_id: int, section_id: int) -> int:
    c = Chunk(
        paper_id=paper_id, section_id=section_id,
        chunk_index=0, text="Chunk text.",
        source_trace=json.dumps({"paper_filename": "paper.pdf", "section": "Results"}),
    )
    return db.insert_chunk(c)


# ── Paper CRUD ────────────────────────────────────────────────────────────────

def test_insert_and_get_paper(db):
    pid = _paper(db)
    paper = db.get_paper(pid)
    assert paper is not None
    assert paper.filename == "paper.pdf"
    assert paper.page_count == 10


def test_get_all_papers(db):
    _paper(db)
    _paper(db)
    papers = db.get_all_papers()
    assert len(papers) == 2


def test_delete_paper(db):
    pid = _paper(db)
    db.delete_paper(pid)
    assert db.get_paper(pid) is None


# ── Section CRUD ──────────────────────────────────────────────────────────────

def test_insert_and_get_sections(db):
    pid = _paper(db)
    sid = _section(db, pid)
    sections = db.get_sections_for_paper(pid)
    assert len(sections) == 1
    assert sections[0].section_name == "Results"


def test_cascade_delete_sections(db):
    pid = _paper(db)
    _section(db, pid)
    db.delete_paper(pid)
    assert db.get_sections_for_paper(pid) == []


# ── Chunk CRUD ────────────────────────────────────────────────────────────────

def test_insert_and_get_chunks(db):
    pid = _paper(db)
    sid = _section(db, pid)
    cid = _chunk(db, pid, sid)
    chunks = db.get_chunks_for_paper(pid)
    assert len(chunks) == 1
    assert chunks[0].text == "Chunk text."


# ── Extraction CRUD ───────────────────────────────────────────────────────────

def test_insert_and_get_extraction(db):
    pid = _paper(db)
    sid = _section(db, pid)
    cid = _chunk(db, pid, sid)
    ext = Extraction(
        chunk_id=cid,
        json_output=json.dumps({"main_result": "test"}),
        model_name="llama3.1",
        status="success",
    )
    eid = db.insert_extraction(ext)
    retrieved = db.get_extraction_for_chunk(cid)
    assert retrieved is not None
    assert retrieved.status == "success"
    assert retrieved.id == eid


def test_update_extraction_edited(db):
    pid = _paper(db)
    sid = _section(db, pid)
    cid = _chunk(db, pid, sid)
    ext = Extraction(
        chunk_id=cid,
        json_output='{"main_result": "original"}',
        model_name="test",
        status="success",
    )
    eid = db.insert_extraction(ext)
    db.update_extraction_edited(eid, '{"main_result": "edited"}')
    updated = db.get_extraction_for_chunk(cid)
    assert updated.edited_json_output == '{"main_result": "edited"}'


# ── Draft CRUD ────────────────────────────────────────────────────────────────

def test_insert_and_get_draft(db):
    draft = Draft(
        title="My Draft",
        selected_extraction_ids=json.dumps([1, 2, 3]),
        draft_text="This suggests that...",
    )
    db.insert_draft(draft)
    drafts = db.get_all_drafts()
    assert len(drafts) == 1
    assert drafts[0].title == "My Draft"
