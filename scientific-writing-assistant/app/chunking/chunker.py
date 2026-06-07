"""Chunk sections into LLM-sized pieces for extraction."""

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from app.ingestion.section_detector import DetectedSection
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    paper_id: int
    section_id: int
    paper_filename: str
    section_name: str
    subsection_name: Optional[str]
    chunk_index: int
    text: str
    source_trace: dict  # serialisable dict


def chunk_section(
    section: DetectedSection,
    paper_id: int,
    section_id: int,
    paper_filename: str,
    max_chunk_size: Optional[int] = None,
) -> List[TextChunk]:
    """
    Split a DetectedSection into chunks.

    Strategy (in order of preference):
    1. Chunk per subsection (if subsections were detected).
    2. Chunk by paragraph groups respecting max_chunk_size.
    """
    config = get_config()
    max_size = max_chunk_size or config.max_chunk_size

    if section.subsections:
        chunks: List[TextChunk] = []
        for sub in section.subsections:
            sub_chunks = _split_text(
                text=sub.text,
                max_size=max_size,
                paper_id=paper_id,
                section_id=section_id,
                paper_filename=paper_filename,
                section_name=section.name,
                subsection_name=sub.name,
                index_offset=len(chunks),
            )
            chunks.extend(sub_chunks)
        return chunks

    return _split_text(
        text=section.text,
        max_size=max_size,
        paper_id=paper_id,
        section_id=section_id,
        paper_filename=paper_filename,
        section_name=section.name,
        subsection_name=None,
        index_offset=0,
    )


def _split_text(
    text: str,
    max_size: int,
    paper_id: int,
    section_id: int,
    paper_filename: str,
    section_name: str,
    subsection_name: Optional[str],
    index_offset: int,
) -> List[TextChunk]:
    """Split text by paragraphs, accumulating up to max_size chars per chunk."""
    if not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[TextChunk] = []
    bucket: List[str] = []
    bucket_size = 0
    idx = index_offset

    for para in paragraphs:
        plen = len(para)
        if bucket_size + plen > max_size and bucket:
            chunks.append(_make_chunk(
                text="\n\n".join(bucket),
                paper_id=paper_id, section_id=section_id,
                paper_filename=paper_filename, section_name=section_name,
                subsection_name=subsection_name, chunk_index=idx,
            ))
            idx += 1
            bucket, bucket_size = [para], plen
        else:
            bucket.append(para)
            bucket_size += plen

    if bucket:
        chunks.append(_make_chunk(
            text="\n\n".join(bucket),
            paper_id=paper_id, section_id=section_id,
            paper_filename=paper_filename, section_name=section_name,
            subsection_name=subsection_name, chunk_index=idx,
        ))

    return chunks


def _make_chunk(
    text: str,
    paper_id: int,
    section_id: int,
    paper_filename: str,
    section_name: str,
    subsection_name: Optional[str],
    chunk_index: int,
) -> TextChunk:
    excerpt = text[:150].replace("\n", " ")
    if len(text) > 150:
        excerpt += "…"
    trace = {
        "paper_filename": paper_filename,
        "section": section_name,
        "subsection": subsection_name,
        "chunk_index": chunk_index,
        "excerpt": excerpt,
    }
    return TextChunk(
        paper_id=paper_id,
        section_id=section_id,
        paper_filename=paper_filename,
        section_name=section_name,
        subsection_name=subsection_name,
        chunk_index=chunk_index,
        text=text,
        source_trace=trace,
    )
