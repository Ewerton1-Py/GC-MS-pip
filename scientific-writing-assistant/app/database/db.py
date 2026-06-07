"""SQLite database manager for the Scientific Writing Assistant."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional

from app.database.models import Chunk, Draft, Extraction, Paper, Section
from app.utils.logger import get_logger

logger = get_logger(__name__)


class Database:
    """Manages all SQLite operations."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        from app.database.migrations import run_migrations
        run_migrations(self)

    # ── Papers ────────────────────────────────────────────────────────────

    def insert_paper(self, paper: Paper) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO papers (filename, path, title, raw_text, page_count, imported_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (paper.filename, paper.path, paper.title, paper.raw_text,
                 paper.page_count, paper.imported_at.isoformat()),
            )
            return cur.lastrowid

    def get_all_papers(self) -> List[Paper]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY imported_at DESC"
            ).fetchall()
        return [self._row_to_paper(r) for r in rows]

    def get_paper(self, paper_id: int) -> Optional[Paper]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE id = ?", (paper_id,)
            ).fetchone()
        return self._row_to_paper(row) if row else None

    def delete_paper(self, paper_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))

    def _row_to_paper(self, row: sqlite3.Row) -> Paper:
        return Paper(
            id=row["id"],
            filename=row["filename"],
            path=row["path"],
            title=row["title"],
            raw_text=row["raw_text"],
            page_count=row["page_count"],
            imported_at=datetime.fromisoformat(row["imported_at"]),
        )

    # ── Sections ──────────────────────────────────────────────────────────

    def insert_section(self, section: Section) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO sections (paper_id, section_name, start_char, end_char, text) "
                "VALUES (?, ?, ?, ?, ?)",
                (section.paper_id, section.section_name,
                 section.start_char, section.end_char, section.text),
            )
            return cur.lastrowid

    def get_sections_for_paper(self, paper_id: int) -> List[Section]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sections WHERE paper_id = ? ORDER BY start_char",
                (paper_id,),
            ).fetchall()
        return [self._row_to_section(r) for r in rows]

    def delete_sections_for_paper(self, paper_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM sections WHERE paper_id = ?", (paper_id,))

    def _row_to_section(self, row: sqlite3.Row) -> Section:
        return Section(
            id=row["id"],
            paper_id=row["paper_id"],
            section_name=row["section_name"],
            start_char=row["start_char"],
            end_char=row["end_char"],
            text=row["text"],
        )

    # ── Chunks ────────────────────────────────────────────────────────────

    def insert_chunk(self, chunk: Chunk) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO chunks (paper_id, section_id, subsection_name, "
                "chunk_index, text, source_trace) VALUES (?, ?, ?, ?, ?, ?)",
                (chunk.paper_id, chunk.section_id, chunk.subsection_name,
                 chunk.chunk_index, chunk.text, chunk.source_trace),
            )
            return cur.lastrowid

    def get_chunks_for_paper(self, paper_id: int) -> List[Chunk]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE paper_id = ? ORDER BY section_id, chunk_index",
                (paper_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_for_section(self, section_id: int) -> List[Chunk]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE section_id = ? ORDER BY chunk_index",
                (section_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def delete_chunks_for_paper(self, paper_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"],
            paper_id=row["paper_id"],
            section_id=row["section_id"],
            subsection_name=row["subsection_name"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            source_trace=row["source_trace"],
        )

    # ── Extractions ───────────────────────────────────────────────────────

    def insert_extraction(self, extraction: Extraction) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO extractions (chunk_id, json_output, edited_json_output, "
                "model_name, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (extraction.chunk_id, extraction.json_output, extraction.edited_json_output,
                 extraction.model_name, extraction.status,
                 extraction.created_at.isoformat(), extraction.updated_at.isoformat()),
            )
            return cur.lastrowid

    def update_extraction_edited(self, extraction_id: int, edited_json: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE extractions SET edited_json_output = ?, updated_at = ? WHERE id = ?",
                (edited_json, datetime.now().isoformat(), extraction_id),
            )

    def get_extraction_for_chunk(self, chunk_id: int) -> Optional[Extraction]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM extractions WHERE chunk_id = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        return self._row_to_extraction(row) if row else None

    def get_all_extractions(self) -> List[Extraction]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM extractions ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_extraction(r) for r in rows]

    def get_extractions_for_paper(self, paper_id: int) -> List[Extraction]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT e.* FROM extractions e "
                "JOIN chunks c ON e.chunk_id = c.id "
                "WHERE c.paper_id = ? ORDER BY e.created_at DESC",
                (paper_id,),
            ).fetchall()
        return [self._row_to_extraction(r) for r in rows]

    def get_extractions_by_ids(self, ids: List[int]) -> List[Extraction]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM extractions WHERE id IN ({placeholders})", ids
            ).fetchall()
        return [self._row_to_extraction(r) for r in rows]

    def _row_to_extraction(self, row: sqlite3.Row) -> Extraction:
        return Extraction(
            id=row["id"],
            chunk_id=row["chunk_id"],
            json_output=row["json_output"],
            edited_json_output=row["edited_json_output"],
            model_name=row["model_name"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    # ── Matrix helper ─────────────────────────────────────────────────────

    def get_all_matrix_rows(self) -> List[Dict]:
        """
        Return flattened rows for the Literature Matrix table and CSV export.

        Per chunk the best available extraction is used:
          1. Most recent LLM extraction (model_name != 'regex')
          2. Fallback: regex extraction

        LLM-specific fields are empty strings / empty lists for regex-only rows.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.filename  AS paper_filename,
                    c.id        AS chunk_id,
                    c.source_trace,
                    c.text      AS chunk_text,
                    c.chunk_index,
                    e.json_output,
                    e.model_name,
                    e.id        AS extraction_id,
                    (e.model_name != 'regex') AS is_llm_int
                FROM extractions e
                JOIN chunks  c ON e.chunk_id  = c.id
                JOIN papers  p ON c.paper_id  = p.id
                WHERE e.status = 'success'
                ORDER BY
                    p.filename,
                    c.chunk_index,
                    (e.model_name != 'regex') DESC,
                    e.id DESC
                """
            ).fetchall()

        seen: set = set()
        result = []

        for row in rows:
            chunk_id = row["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            try:
                trace = json.loads(row["source_trace"])
            except Exception:
                trace = {}
            try:
                ext = json.loads(row["json_output"])
            except Exception:
                ext = {}

            is_llm     = bool(row["is_llm_int"])
            model_name = row["model_name"]

            excerpt = row["chunk_text"][:120].replace("\n", " ")
            if len(row["chunk_text"]) > 120:
                excerpt += "…"

            if is_llm:
                analytical_method = ext.get("analytical_method", "")
                compounds         = ext.get("compounds", [])
                isotopes          = ext.get("isotope_systems", [])
                values            = ext.get("quantitative_values", [])
                meteorites        = ext.get("meteorites_or_samples", [])
            else:
                methods_list      = ext.get("analytical_methods", [])
                analytical_method = "; ".join(methods_list) if methods_list else ""
                compounds  = ext.get("compounds", [])
                isotopes   = ext.get("isotope_systems", [])
                values     = ext.get("quantitative_values", [])
                meteorites = ext.get("meteorites", [])

            result.append({
                "extraction_id":               row["extraction_id"],
                "paper":                       row["paper_filename"],
                "section":                     trace.get("section", ""),
                "subsection":                  trace.get("subsection") or "",
                "chunk_index":                 row["chunk_index"],
                "excerpt":                     excerpt,
                "is_llm":                      is_llm,
                "model_name":                  model_name,
                "source":                      f"LLM ({model_name})" if is_llm else "regex",
                # LLM-specific fields (empty for regex-only rows)
                "what_was_measured":           ext.get("what_was_measured", "") if is_llm else "",
                "sample_or_material":          ext.get("sample_or_material", "") if is_llm else "",
                "analytical_method":           analytical_method,
                "main_result":                 ext.get("main_result", "") if is_llm else "",
                "authors_interpretation":      ext.get("authors_interpretation", "") if is_llm else "",
                "limitations_or_uncertainties": ext.get("limitations_or_uncertainties", "") if is_llm else "",
                "risk_of_overinterpretation":  ext.get("risk_of_overinterpretation", "") if is_llm else "",
                "evidence_sentences":          ext.get("evidence_sentences", []) if is_llm else [],
                # Shared fields (populated from whichever extraction is active)
                "compounds":       compounds,
                "isotope_systems": isotopes,
                "quantitative_values": values,
                "meteorites":      meteorites,
            })

        return result

    # ── TODO: Draft table methods ─────────────────────────────────────────
    # TODO: Add insert_draft / get_all_drafts when Draft Builder is implemented.
