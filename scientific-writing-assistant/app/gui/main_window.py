"""
Main application window — three tabs:
  Tab 1  Import PDFs
  Tab 2  Detected Sections
  Tab 3  Literature Matrix  (regex + optional Ollama LLM extraction)

# TODO: Add tabs for paper comparison, draft builder, Markdown/DOCX export.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QColor, QBrush, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSplitter, QStatusBar,
    QTabWidget, QTableWidget, QTableWidgetItem,
    QTextBrowser, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from app.chunking.chunker import TextChunk, chunk_section
from app.database.db import Database
from app.database.models import Chunk, Paper, Section
from app.export.export_csv import export_matrix_csv
from app.extraction.structured_extractor import StructuredExtractor
from app.ingestion.pdf_loader import PDFLoadError, load_pdf
from app.ingestion.section_detector import DetectedSection, detect_sections
from app.ingestion.text_cleaner import clean_text
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Background worker
# ─────────────────────────────────────────────────────────────────────────────

class IngestWorker(QThread):
    """
    Runs in a background thread:
      1. Load PDF text via PyMuPDF
      2. Clean text
      3. Detect sections
      4. Save paper + sections to SQLite
      5. Chunk priority sections (Results, Discussion, Results and Discussion)
      6. Run regex-based extraction on each chunk
      7. Save chunks + extractions to SQLite
    """

    progress   = Signal(str)           # status message
    paper_done = Signal(int, str)      # (paper_id, filename)
    finished   = Signal()
    error      = Signal(str)           # (error message)

    def __init__(self, paths: List[str], db: Database) -> None:
        super().__init__()
        self._paths = paths
        self._db = db

    def run(self) -> None:
        cfg = get_config()
        priority = [p.lower() for p in cfg.priority_sections]
        extractor = StructuredExtractor(self._db)

        for path in self._paths:
            filename = Path(path).name
            try:
                # 1. Load PDF
                self.progress.emit(f"Loading {filename}…")
                data = load_pdf(path)

                # 2. Clean text
                cleaned = clean_text(data["raw_text"])

                # 3. Detect sections
                self.progress.emit(f"Detecting sections in {filename}…")
                detected = detect_sections(cleaned)

                # 4. Save paper
                paper = Paper(
                    filename=data["filename"],
                    path=data["path"],
                    title=data["title"],
                    raw_text=cleaned,
                    page_count=data["page_count"],
                )
                paper_id = self._db.insert_paper(paper)

                # 5. Save sections
                section_ids: Dict[str, int] = {}
                for sec in detected:
                    db_sec = Section(
                        paper_id=paper_id,
                        section_name=sec.name,
                        start_char=sec.start_char,
                        end_char=sec.end_char,
                        text=sec.text,
                    )
                    sec_id = self._db.insert_section(db_sec)
                    section_ids[sec.name] = sec_id

                # 6. Chunk priority sections + run regex extraction
                self.progress.emit(f"Chunking and extracting {filename}…")
                for sec in detected:
                    is_priority = any(p in sec.name.lower() for p in priority)
                    if not is_priority:
                        continue

                    sec_id = section_ids.get(sec.name, 0)
                    text_chunks = chunk_section(
                        section=sec,
                        paper_id=paper_id,
                        section_id=sec_id,
                        paper_filename=data["filename"],
                    )
                    for tc in text_chunks:
                        db_chunk = Chunk(
                            paper_id=tc.paper_id,
                            section_id=tc.section_id,
                            subsection_name=tc.subsection_name,
                            chunk_index=tc.chunk_index,
                            text=tc.text,
                            source_trace=json.dumps(tc.source_trace),
                        )
                        chunk_id = self._db.insert_chunk(db_chunk)
                        extractor.extract_chunk(
                            chunk_db_id=chunk_id,
                            chunk_text=tc.text,
                            source_trace=tc.source_trace,
                        )

                self.paper_done.emit(paper_id, filename)
                logger.info(f"Imported {filename}: {len(detected)} sections")

            except PDFLoadError as exc:
                self.error.emit(f"{filename}: {exc}")
            except Exception as exc:
                logger.exception(f"Unexpected error importing {filename}")
                self.error.emit(f"{filename}: {exc}")

        self.finished.emit()


# ─────────────────────────────────────────────────────────────────────────────
# LLM extraction worker
# ─────────────────────────────────────────────────────────────────────────────

class LLMExtractionWorker(QThread):
    """
    Runs LLM extraction for one paper (or all papers) in a background thread.
    Calls LLMExtractor.extract_paper() which sends each priority chunk to Ollama,
    validates the JSON response, and saves results to the extractions table.
    """

    progress = Signal(int, int, str)   # (current, total, message)
    finished = Signal(int, int)        # (n_success, n_failed)
    error    = Signal(str)

    def __init__(
        self,
        paper_id: Optional[int],   # None = all papers
        db: Database,
        client,                    # OllamaClient
    ) -> None:
        super().__init__()
        self._paper_id = paper_id
        self._db       = db
        self._client   = client

    def run(self) -> None:
        from app.extraction.structured_extractor import LLMExtractor

        extractor = LLMExtractor(self._db, self._client)

        papers = (
            [self._db.get_paper(self._paper_id)]
            if self._paper_id is not None
            else self._db.get_all_papers()
        )

        n_success = 0
        n_failed  = 0

        for paper in papers:
            if paper is None:
                continue
            try:
                exts = extractor.extract_paper(
                    paper_id=paper.id,
                    priority_only=True,
                    progress_fn=lambda i, t, m: self.progress.emit(i, t, m),
                )
                for ext in exts:
                    if ext.status == "success":
                        n_success += 1
                    else:
                        n_failed += 1
            except Exception as exc:
                logger.exception(f"LLM extraction error for paper {paper.id}")
                self.error.emit(str(exc))

        self.finished.emit(n_success, n_failed)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Import PDFs
# ─────────────────────────────────────────────────────────────────────────────

class ImportTab(QWidget):
    """
    Import one or more PDF files.
    Shows a table of all imported papers with filename, title, page count,
    detected section names, and import status.
    """

    papers_changed = Signal()   # emitted after every import or deletion

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._worker: Optional[IngestWorker] = None
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # ── Toolbar ──────────────────────────────────────────────────────
        bar = QHBoxLayout()

        self._btn_import = QPushButton("Import PDF(s)…")
        self._btn_import.setToolTip("Select one or more PDF files to import")
        self._btn_import.clicked.connect(self._import)
        bar.addWidget(self._btn_import)

        self._btn_remove = QPushButton("Remove Selected")
        self._btn_remove.setToolTip("Delete selected paper and all its data")
        self._btn_remove.setEnabled(False)
        self._btn_remove.clicked.connect(self._remove_selected)
        bar.addWidget(self._btn_remove)

        bar.addStretch()
        self._lbl_status = QLabel("Ready.")
        bar.addWidget(self._lbl_status)
        layout.addLayout(bar)

        # ── Progress ──────────────────────────────────────────────────────
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setFixedHeight(6)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        # ── Table ─────────────────────────────────────────────────────────
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            ["Filename", "Title", "Pages", "Detected Sections", "Status"]
        )
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.itemSelectionChanged.connect(
            lambda: self._btn_remove.setEnabled(
                bool(self._table.selectedItems())
            )
        )
        layout.addWidget(self._table)

        # ── Hint ──────────────────────────────────────────────────────────
        hint = QLabel(
            "Imported papers are stored locally in SQLite. "
            "Priority sections (Results, Discussion) are chunked and "
            "analysed automatically."
        )
        hint.setStyleSheet("color: #666; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

    # ── Slots ─────────────────────────────────────────────────────────────

    def _import(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select PDF files", "", "PDF Files (*.pdf)"
        )
        if not paths:
            return

        self._btn_import.setEnabled(False)
        self._btn_remove.setEnabled(False)
        self._progress.setVisible(True)
        self._lbl_status.setText("Importing…")

        self._worker = IngestWorker(paths, self._db)
        self._worker.progress.connect(self._lbl_status.setText)
        self._worker.paper_done.connect(
            lambda pid, fn: (self._refresh(), self.papers_changed.emit())
        )
        self._worker.error.connect(
            lambda msg: QMessageBox.warning(self, "Import Error", msg)
        )
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_finished(self) -> None:
        self._btn_import.setEnabled(True)
        self._progress.setVisible(False)
        self._lbl_status.setText(
            f"Done. {self._table.rowCount()} paper(s) in database."
        )

    def _remove_selected(self) -> None:
        rows = sorted(
            {idx.row() for idx in self._table.selectedIndexes()}, reverse=True
        )
        if not rows:
            return
        reply = QMessageBox.question(
            self, "Confirm Removal",
            f"Remove {len(rows)} paper(s) and all associated data?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        for row in rows:
            item = self._table.item(row, 0)
            if item:
                paper_id = item.data(Qt.UserRole)
                if paper_id:
                    self._db.delete_paper(paper_id)
            self._table.removeRow(row)
        self.papers_changed.emit()
        self._lbl_status.setText(
            f"{self._table.rowCount()} paper(s) in database."
        )

    def _refresh(self) -> None:
        self._table.setRowCount(0)
        for paper in self._db.get_all_papers():
            sections = self._db.get_sections_for_paper(paper.id)
            sec_names = ", ".join(s.section_name for s in sections)
            row = self._table.rowCount()
            self._table.insertRow(row)

            fn_item = QTableWidgetItem(paper.filename)
            fn_item.setData(Qt.UserRole, paper.id)
            self._table.setItem(row, 0, fn_item)
            self._table.setItem(row, 1, QTableWidgetItem(paper.title or "—"))
            self._table.setItem(row, 2, QTableWidgetItem(str(paper.page_count)))
            self._table.setItem(row, 3, QTableWidgetItem(sec_names or "none"))
            self._table.setItem(row, 4, QTableWidgetItem("Imported"))


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Detected Sections
# ─────────────────────────────────────────────────────────────────────────────

class SectionsTab(QWidget):
    """
    Browse the sections detected in each imported paper.
    Left panel: paper list.
    Right panel: section tree (name + character length) + text preview.
    Priority sections are highlighted in bold.
    """

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # ── Left: paper list ──────────────────────────────────────────────
        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(4, 4, 4, 4)
        left_l.addWidget(QLabel("<b>Imported Papers</b>"))
        self._paper_list = QListWidget()
        self._paper_list.currentItemChanged.connect(self._on_paper_selected)
        left_l.addWidget(self._paper_list)
        splitter.addWidget(left)

        # ── Right: section tree + text preview ────────────────────────────
        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(4, 4, 4, 4)

        right_l.addWidget(QLabel(
            "<b>Detected Sections</b> "
            "<span style='color:#666;font-size:11px'>"
            "(bold = priority for chunking)</span>"
        ))
        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Section", "Chars", "Chunks"])
        self._tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tree.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._tree.itemClicked.connect(self._on_section_clicked)
        right_l.addWidget(self._tree, stretch=2)

        right_l.addWidget(QLabel("<b>Text Preview</b>"))
        self._preview = QTextBrowser()
        self._preview.setReadOnly(True)
        self._preview.setPlaceholderText("Click a section to preview its text.")
        right_l.addWidget(self._preview, stretch=3)

        splitter.addWidget(right)
        splitter.setSizes([260, 840])

    def refresh_papers(self) -> None:
        """Re-populate the paper list from DB."""
        current = (
            self._paper_list.currentItem().data(Qt.UserRole)
            if self._paper_list.currentItem() else None
        )
        self._paper_list.clear()
        for paper in self._db.get_all_papers():
            item = QListWidgetItem(paper.filename)
            item.setData(Qt.UserRole, paper.id)
            self._paper_list.addItem(item)
            if paper.id == current:
                self._paper_list.setCurrentItem(item)

    def _on_paper_selected(self, current, _prev) -> None:
        if not current:
            self._tree.clear()
            return
        self._populate_tree(current.data(Qt.UserRole))

    def _populate_tree(self, paper_id: int) -> None:
        self._tree.clear()
        self._preview.clear()

        cfg = get_config()
        priority = [p.lower() for p in cfg.priority_sections]

        sections = self._db.get_sections_for_paper(paper_id)
        chunks_by_section: Dict[int, int] = {}
        for chunk in self._db.get_chunks_for_paper(paper_id):
            chunks_by_section[chunk.section_id] = (
                chunks_by_section.get(chunk.section_id, 0) + 1
            )

        for sec in sections:
            is_priority = any(p in sec.section_name.lower() for p in priority)
            n_chunks = chunks_by_section.get(sec.id, 0)

            item = QTreeWidgetItem([
                sec.section_name,
                f"{len(sec.text):,}",
                str(n_chunks) if n_chunks else "—",
            ])
            item.setData(0, Qt.UserRole, sec.text)

            if is_priority:
                font = QFont()
                font.setBold(True)
                item.setFont(0, font)
                item.setForeground(0, QBrush(QColor("#0055cc")))

            self._tree.addTopLevelItem(item)

    def _on_section_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        text = item.data(0, Qt.UserRole) or ""
        preview = text[:6000]
        if len(text) > 6000:
            preview += f"\n\n… [{len(text) - 6000:,} more characters]"
        self._preview.setPlainText(preview)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Literature Matrix
# ─────────────────────────────────────────────────────────────────────────────

class MatrixTab(QWidget):
    """
    Displays extracted chunk data in a searchable, filterable table.
    Supports both regex-only rows (white) and LLM-enriched rows (light blue).

    The LLM Extraction panel lets the user pick a paper (or all papers),
    trigger Ollama extraction, and monitor progress.  After extraction the
    table refreshes automatically and shows the richer LLM fields.

    Columns: Paper | Section | Sub-section | Chunk | Source | Excerpt |
             What Measured | Sample | Method | Main Result | Interpretation |
             Limitations | OI Risk | Compounds | Isotopes | Values | Evidence
    """

    _COLUMNS = [
        ("Paper",          "paper"),
        ("Section",        "section"),
        ("Sub-section",    "subsection"),
        ("Chunk",          "chunk_index"),
        ("Source",         "source"),
        ("Excerpt",        "excerpt"),
        ("What Measured",  "what_was_measured"),
        ("Sample",         "sample_or_material"),
        ("Method",         "analytical_method"),
        ("Main Result",    "main_result"),
        ("Interpretation", "authors_interpretation"),
        ("Limitations",    "limitations_or_uncertainties"),
        ("OI Risk",        "risk_of_overinterpretation"),
        ("Compounds",      "compounds"),
        ("Isotopes",       "isotope_systems"),
        ("Values",         "quantitative_values"),
        ("Evidence",       "evidence_sentences"),
    ]

    _LLM_BG = QColor("#ddeeff")   # light blue for LLM-enriched rows

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db          = db
        self._all_rows:   List[Dict] = []
        self._llm_worker: Optional[LLMExtractionWorker] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # ── Top toolbar ───────────────────────────────────────────────────
        bar = QHBoxLayout()

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setToolTip("Reload all extraction data from database")
        btn_refresh.clicked.connect(self.refresh)
        bar.addWidget(btn_refresh)

        self._btn_export = QPushButton("Export to CSV…")
        self._btn_export.setToolTip("Save the current (filtered) rows to a CSV file")
        self._btn_export.clicked.connect(self._export_csv)
        bar.addWidget(self._btn_export)

        bar.addStretch()
        bar.addWidget(QLabel("Filter:"))
        self._filter = QLineEdit()
        self._filter.setPlaceholderText("Keyword across all columns…")
        self._filter.setFixedWidth(260)
        self._filter.textChanged.connect(self._apply_filter)
        bar.addWidget(self._filter)

        self._lbl_count = QLabel("0 rows")
        bar.addWidget(self._lbl_count)
        layout.addLayout(bar)

        # ── LLM Extraction panel ──────────────────────────────────────────
        llm_bar = QHBoxLayout()
        llm_bar.addWidget(QLabel("LLM Extraction:"))

        self._paper_combo = QComboBox()
        self._paper_combo.setMinimumWidth(220)
        self._paper_combo.setToolTip("Select a paper or run on all imported papers")
        llm_bar.addWidget(self._paper_combo)

        self._btn_llm = QPushButton("Run LLM Extraction")
        self._btn_llm.setToolTip(
            "Send priority-section chunks to Ollama and save structured results"
        )
        self._btn_llm.clicked.connect(self._run_llm)
        llm_bar.addWidget(self._btn_llm)

        self._lbl_ollama = QLabel("● Ollama: —")
        self._lbl_ollama.setStyleSheet("color: #888888;")
        llm_bar.addWidget(self._lbl_ollama)

        llm_bar.addStretch()
        layout.addLayout(llm_bar)

        self._llm_progress = QProgressBar()
        self._llm_progress.setFixedHeight(6)
        self._llm_progress.setVisible(False)
        layout.addWidget(self._llm_progress)

        self._lbl_llm_status = QLabel("")
        self._lbl_llm_status.setStyleSheet("font-size: 11px; color: #444;")
        self._lbl_llm_status.setVisible(False)
        layout.addWidget(self._lbl_llm_status)

        # ── Table ─────────────────────────────────────────────────────────
        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels([c[0] for c in self._COLUMNS])
        hh = self._table.horizontalHeader()

        # Compact identity columns
        for col in (0, 1, 2, 3, 4):        # Paper–Source
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        # Stretched text columns
        hh.setSectionResizeMode(5, QHeaderView.Stretch)   # Excerpt
        # User-resizable LLM columns with sensible defaults
        for col in range(6, len(self._COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.Interactive)
            self._table.setColumnWidth(col, 160)

        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(False)   # manual row colours below
        self._table.setWordWrap(False)
        layout.addWidget(self._table)

        # ── Legend / disclaimer ───────────────────────────────────────────
        note = QLabel(
            "■ Blue rows: LLM (Ollama) extraction.  "
            "■ White rows: regex only.  "
            "Verify all fields against source PDFs before use in any manuscript."
        )
        note.setStyleSheet("color: #555; font-size: 11px;")
        note.setWordWrap(True)
        layout.addWidget(note)

    # ── Data refresh ──────────────────────────────────────────────────────

    def refresh(self) -> None:
        self._refresh_paper_combo()
        self._check_ollama_status()
        self._all_rows = self._db.get_all_matrix_rows()
        self._apply_filter(self._filter.text())

    def _refresh_paper_combo(self) -> None:
        current_id = self._paper_combo.currentData()
        self._paper_combo.clear()
        self._paper_combo.addItem("All papers", userData=None)
        for paper in self._db.get_all_papers():
            self._paper_combo.addItem(paper.filename, userData=paper.id)
            if paper.id == current_id:
                self._paper_combo.setCurrentIndex(self._paper_combo.count() - 1)

    def _check_ollama_status(self) -> None:
        from app.llm.local_model_client import OllamaClient
        try:
            available = OllamaClient().is_available()
        except Exception:
            available = False
        if available:
            self._lbl_ollama.setText("● Ollama: online")
            self._lbl_ollama.setStyleSheet("color: #006600;")
        else:
            self._lbl_ollama.setText("○ Ollama: offline")
            self._lbl_ollama.setStyleSheet("color: #cc0000;")

    def _apply_filter(self, text: str) -> None:
        if text.strip():
            tl = text.lower()
            rows = [
                r for r in self._all_rows
                if any(tl in str(v).lower() for v in r.values())
            ]
        else:
            rows = self._all_rows
        self._populate(rows)

    def _populate(self, rows: List[Dict]) -> None:
        self._table.setRowCount(0)
        for row in rows:
            r = self._table.rowCount()
            self._table.insertRow(r)
            is_llm = row.get("is_llm", False)
            for col, (_, key) in enumerate(self._COLUMNS):
                val = row.get(key, "")
                if isinstance(val, list):
                    val = "; ".join(str(v) for v in val) if val else "—"
                elif not val and val != 0:
                    val = "—"
                cell = QTableWidgetItem(str(val))
                cell.setData(Qt.UserRole, row.get("extraction_id"))
                if is_llm:
                    cell.setBackground(self._LLM_BG)
                self._table.setItem(r, col, cell)
        self._table.resizeRowsToContents()
        self._lbl_count.setText(f"{len(rows)} row(s)")

    # ── LLM extraction ────────────────────────────────────────────────────

    def _run_llm(self) -> None:
        from app.llm.local_model_client import OllamaClient

        client = OllamaClient()
        if not client.is_available():
            QMessageBox.warning(
                self, "Ollama Unavailable",
                "Ollama is not reachable or the configured model is not loaded.\n\n"
                "Start Ollama and make sure the model is pulled:\n"
                f"  ollama pull {client.model}",
            )
            self._check_ollama_status()
            return

        paper_id = self._paper_combo.currentData()   # None = all papers

        self._btn_llm.setEnabled(False)
        self._llm_progress.setRange(0, 0)            # indeterminate until first chunk
        self._llm_progress.setVisible(True)
        self._lbl_llm_status.setText("Starting extraction…")
        self._lbl_llm_status.setVisible(True)

        self._llm_worker = LLMExtractionWorker(paper_id, self._db, client)
        self._llm_worker.progress.connect(self._on_llm_progress)
        self._llm_worker.finished.connect(self._on_llm_finished)
        self._llm_worker.error.connect(
            lambda msg: QMessageBox.warning(self, "LLM Extraction Error", msg)
        )
        self._llm_worker.start()

    def _on_llm_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self._llm_progress.setRange(0, total)
            self._llm_progress.setValue(current)
        self._lbl_llm_status.setText(f"[{current}/{total}] {message}")

    def _on_llm_finished(self, n_success: int, n_failed: int) -> None:
        self._btn_llm.setEnabled(True)
        self._llm_progress.setVisible(False)
        status = f"Extraction complete — {n_success} chunk(s) succeeded"
        if n_failed:
            status += f", {n_failed} failed"
        self._lbl_llm_status.setText(status)
        self.refresh()

    # ── CSV export ────────────────────────────────────────────────────────

    def _export_csv(self) -> None:
        rows = self._all_rows
        if not rows:
            QMessageBox.information(
                self, "No Data",
                "Import papers first to populate the matrix."
            )
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Literature Matrix", "literature_matrix.csv", "CSV (*.csv)"
        )
        if not path:
            return

        list_fields = (
            "compounds", "isotope_systems", "quantitative_values",
            "meteorites", "evidence_sentences",
        )
        flat_rows = []
        for row in rows:
            flat = dict(row)
            for key in list_fields:
                v = flat.get(key, [])
                flat[key] = "; ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            flat_rows.append(flat)

        export_matrix_csv(flat_rows, path)
        QMessageBox.information(self, "Exported", f"Saved to:\n{path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    """Top-level window with three-tab MVP layout."""

    def __init__(self, db: Database) -> None:
        super().__init__()
        self._db = db
        self.setWindowTitle("Scientific Writing Assistant")
        self.setMinimumSize(1050, 680)

        self._build_menu()
        self._build_tabs()
        self._build_status_bar()
        self._wire()

    # ── Construction ──────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        help_menu = mb.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _build_tabs(self) -> None:
        self._tabs = QTabWidget()
        self.setCentralWidget(self._tabs)

        self._import_tab  = ImportTab(self._db)
        self._sections_tab = SectionsTab(self._db)
        self._matrix_tab  = MatrixTab(self._db)

        self._tabs.addTab(self._import_tab,   "1 · Import PDFs")
        self._tabs.addTab(self._sections_tab, "2 · Detected Sections")
        self._tabs.addTab(self._matrix_tab,   "3 · Literature Matrix")

        # TODO: Tab 4 — Compare Papers
        # TODO: Tab 5 — Draft Builder (manuscript paragraphs)
        # TODO: Tab 6 — Export (Markdown / DOCX)

    def _build_status_bar(self) -> None:
        bar = QStatusBar()
        self.setStatusBar(bar)
        self._lbl_db = QLabel()
        bar.addPermanentWidget(self._lbl_db)
        self._refresh_status()

    def _wire(self) -> None:
        self._import_tab.papers_changed.connect(self._on_papers_changed)
        self._tabs.currentChanged.connect(self._on_tab_changed)

    # ── Slots ─────────────────────────────────────────────────────────────

    def _on_papers_changed(self) -> None:
        self._sections_tab.refresh_papers()
        self._matrix_tab.refresh()
        self._refresh_status()

    def _on_tab_changed(self, idx: int) -> None:
        tab = self._tabs.widget(idx)
        if isinstance(tab, MatrixTab):
            tab.refresh()

    def _refresh_status(self) -> None:
        n = len(self._db.get_all_papers())
        self._lbl_db.setText(f"{n} paper(s) in database")

    # ── Dialogs ───────────────────────────────────────────────────────────

    def _show_about(self) -> None:
        QMessageBox.information(
            self, "About",
            "<b>Scientific Writing Assistant</b><br><br>"
            "Import PDFs → detect sections → chunk priority sections → "
            "regex extraction (auto) → optional Ollama LLM extraction → "
            "literature matrix → export CSV.<br><br>"
            "<b>LLM extraction</b> requires a running Ollama instance "
            "(see Literature Matrix tab). Blue rows = LLM-enriched.<br><br>"
            "<b>Not yet implemented:</b> paper comparison, draft builder, "
            "Markdown / DOCX export.<br><br>"
            "All extracted data must be verified against source papers.",
        )
