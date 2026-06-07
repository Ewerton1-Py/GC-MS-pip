"""Data models for the Scientific Writing Assistant."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class Paper:
    filename: str
    path: str
    raw_text: str
    page_count: int
    id: Optional[int] = None
    title: Optional[str] = None
    imported_at: datetime = field(default_factory=datetime.now)


@dataclass
class Section:
    paper_id: int
    section_name: str
    start_char: int
    end_char: int
    text: str
    id: Optional[int] = None


@dataclass
class Chunk:
    paper_id: int
    section_id: int
    chunk_index: int
    text: str
    source_trace: str  # JSON string
    id: Optional[int] = None
    subsection_name: Optional[str] = None


@dataclass
class Extraction:
    chunk_id: int
    json_output: str
    model_name: str
    status: str  # "success" | "failed" | "pending"
    id: Optional[int] = None
    edited_json_output: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class Draft:
    title: str
    selected_extraction_ids: str  # JSON list
    draft_text: str
    id: Optional[int] = None
    created_at: datetime = field(default_factory=datetime.now)
