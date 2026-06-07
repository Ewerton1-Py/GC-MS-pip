"""Database schema creation and migrations."""

from app.utils.logger import get_logger

logger = get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS papers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT    NOT NULL,
    path        TEXT    NOT NULL,
    title       TEXT,
    raw_text    TEXT    NOT NULL,
    page_count  INTEGER NOT NULL,
    imported_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS sections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id     INTEGER NOT NULL,
    section_name TEXT    NOT NULL,
    start_char   INTEGER NOT NULL,
    end_char     INTEGER NOT NULL,
    text         TEXT    NOT NULL,
    FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL,
    section_id       INTEGER NOT NULL,
    subsection_name  TEXT,
    chunk_index      INTEGER NOT NULL,
    text             TEXT    NOT NULL,
    source_trace     TEXT    NOT NULL,
    FOREIGN KEY (paper_id)   REFERENCES papers(id)   ON DELETE CASCADE,
    FOREIGN KEY (section_id) REFERENCES sections(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS extractions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id            INTEGER NOT NULL,
    json_output         TEXT    NOT NULL,
    edited_json_output  TEXT,
    model_name          TEXT    NOT NULL,
    status              TEXT    NOT NULL DEFAULT 'pending',
    created_at          TEXT    NOT NULL,
    updated_at          TEXT    NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS drafts (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    title                   TEXT NOT NULL,
    selected_extraction_ids TEXT NOT NULL,
    draft_text              TEXT NOT NULL,
    created_at              TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sections_paper_id    ON sections(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_paper_id      ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_section_id    ON chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_extractions_chunk_id ON extractions(chunk_id);
"""


def run_migrations(db) -> None:
    """Apply all schema migrations."""
    with db.connection() as conn:
        conn.executescript(_DDL)
    logger.info("Database schema ready.")
