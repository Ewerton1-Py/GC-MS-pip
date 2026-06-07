"""
Tab 3 – Extract Summaries
Tab 4 – Literature Matrix
"""

import json
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSplitter,
    QTableWidget, QTableWidgetItem, QTextBrowser, QTextEdit,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
    QLineEdit,
)

from app.chunking.chunker import TextChunk, chunk_section
from app.database.db import Database
from app.database.models import Chunk, Extraction
from app.extraction.structured_extractor import StructuredExtractor
from app.ingestion.section_detector import detect_sections
from app.llm.local_model_client import OllamaClient
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Extraction worker ─────────────────────────────────────────────────────────

class ExtractionWorker(QThread):
    progress = Signal(int, int, str)
    finished = Signal(list)   # list[Extraction]
    error = Signal(str)

    def __init__(
        self,
        paper_id: int,
        db: Database,
        client: OllamaClient,
    ) -> None:
        super().__init__()
        self._paper_id = paper_id
        self._db = db
        self._client = client

    def run(self) -> None:
        try:
            extractor = StructuredExtractor(self._db, self._client)
            results = extractor.extract_paper(
                self._paper_id,
                priority_only=True,
                progress_fn=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished.emit(results)
        except Exception as exc:
            logger.exception("Extraction worker error")
            self.error.emit(str(exc))


# ── Chunking helper ───────────────────────────────────────────────────────────

def ensure_chunks_exist(paper_id: int, db: Database) -> int:
    """Chunk the paper's sections if not already done. Returns chunk count."""
    existing = db.get_chunks_for_paper(paper_id)
    if existing:
        return len(existing)

    paper = db.get_paper(paper_id)
    if not paper:
        return 0

    sections = db.get_sections_for_paper(paper_id)
    total = 0
    for sec in sections:
        text_chunks = chunk_section(
            section=_section_to_detected(sec),
            paper_id=paper_id,
            section_id=sec.id,
            paper_filename=paper.filename,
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
            db.insert_chunk(db_chunk)
            total += 1
    return total


def _section_to_detected(sec):
    from app.ingestion.section_detector import DetectedSection
    return DetectedSection(
        name=sec.section_name,
        start_char=sec.start_char,
        end_char=sec.end_char,
        text=sec.text,
    )


# ── Tab 3: Extract Summaries ──────────────────────────────────────────────────

class ExtractTab(QWidget):
    extraction_done = Signal()

    def __init__(self, db: Database, client: OllamaClient, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._client = client
        self._worker: Optional[ExtractionWorker] = None
        self._current_paper_id: Optional[int] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Paper selector + controls
        top = QHBoxLayout()
        top.addWidget(QLabel("Paper:"))
        self._combo = QComboBox()
        self._combo.setMinimumWidth(300)
        self._combo.currentIndexChanged.connect(self._on_paper_changed)
        top.addWidget(self._combo)
        top.addStretch()

        self._btn_run = QPushButton("Run Extraction (Priority Sections)")
        self._btn_run.clicked.connect(self._run_extraction)
        top.addWidget(self._btn_run)
        layout.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        self._lbl_status = QLabel("")
        layout.addWidget(self._lbl_status)

        # Splitter: chunk list | detail
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # Left: extraction list
        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.addWidget(QLabel("<b>Extracted Chunks</b>"))
        self._chunk_list = QTableWidget(0, 3)
        self._chunk_list.setHorizontalHeaderLabels(["Section", "Chunk", "Status"])
        self._chunk_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._chunk_list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._chunk_list.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._chunk_list.itemSelectionChanged.connect(self._on_chunk_selected)
        left_l.addWidget(self._chunk_list)
        splitter.addWidget(left)

        # Right: detail panel
        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.addWidget(QLabel("<b>Extraction Detail</b> (editable)"))
        self._detail = QTextEdit()
        self._detail.setPlaceholderText("Select a chunk to view extraction.")
        right_l.addWidget(self._detail)

        save_btn = QPushButton("Save Edited JSON")
        save_btn.clicked.connect(self._save_edit)
        right_l.addWidget(save_btn)
        splitter.addWidget(right)
        splitter.setSizes([350, 650])

    def refresh_papers(self) -> None:
        self._combo.clear()
        for paper in self._db.get_all_papers():
            self._combo.addItem(paper.filename, paper.id)

    def _on_paper_changed(self, _idx: int) -> None:
        paper_id = self._combo.currentData()
        if paper_id is not None:
            self._current_paper_id = paper_id
            self._refresh_chunk_list(paper_id)

    def _run_extraction(self) -> None:
        paper_id = self._combo.currentData()
        if paper_id is None:
            QMessageBox.information(self, "No Paper", "Import a paper first.")
            return

        if not self._client.is_available():
            QMessageBox.warning(
                self, "LLM Unavailable",
                "Ollama is not running or the model is not loaded.\n"
                "Enable mock_mode in config.yaml to test without LLM."
            )
            return

        n_chunks = ensure_chunks_exist(paper_id, self._db)
        if n_chunks == 0:
            QMessageBox.warning(self, "No Chunks", "No sections found for this paper.")
            return

        self._btn_run.setEnabled(False)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._lbl_status.setText("Running extraction…")

        self._worker = ExtractionWorker(paper_id, self._db, self._client)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, current: int, total: int, msg: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(current)
        self._lbl_status.setText(msg)

    def _on_done(self, extractions: list) -> None:
        self._btn_run.setEnabled(True)
        self._progress.setVisible(False)
        self._lbl_status.setText(
            f"Extraction complete: {len(extractions)} chunks processed."
        )
        self._refresh_chunk_list(self._current_paper_id)
        self.extraction_done.emit()

    def _on_error(self, msg: str) -> None:
        self._btn_run.setEnabled(True)
        self._progress.setVisible(False)
        QMessageBox.critical(self, "Extraction Error", msg)

    def _refresh_chunk_list(self, paper_id: Optional[int]) -> None:
        self._chunk_list.setRowCount(0)
        if paper_id is None:
            return
        for chunk in self._db.get_chunks_for_paper(paper_id):
            ext = self._db.get_extraction_for_chunk(chunk.id)
            row = self._chunk_list.rowCount()
            self._chunk_list.insertRow(row)
            self._chunk_list.setItem(row, 0, QTableWidgetItem(chunk.section_name))
            self._chunk_list.setItem(row, 1, QTableWidgetItem(str(chunk.chunk_index)))
            status = ext.status if ext else "pending"
            status_item = QTableWidgetItem(status)
            if status == "success":
                status_item.setForeground(QBrush(QColor("#2a9d2a")))
            elif status == "failed":
                status_item.setForeground(QBrush(QColor("#cc0000")))
            self._chunk_list.setItem(row, 2, status_item)
            # Store ids for lookup
            self._chunk_list.item(row, 0).setData(Qt.UserRole, chunk.id)
            if ext:
                self._chunk_list.item(row, 1).setData(Qt.UserRole, ext.id)

    def _on_chunk_selected(self) -> None:
        rows = self._chunk_list.selectedItems()
        if not rows:
            return
        row = self._chunk_list.currentRow()
        chunk_id = self._chunk_list.item(row, 0).data(Qt.UserRole)
        ext = self._db.get_extraction_for_chunk(chunk_id)
        if ext:
            display_json = ext.edited_json_output or ext.json_output
            try:
                parsed = json.loads(display_json)
                self._detail.setPlainText(
                    json.dumps(parsed, indent=2, ensure_ascii=False)
                )
            except Exception:
                self._detail.setPlainText(display_json)
        else:
            self._detail.setPlainText("No extraction yet for this chunk.")

    def _save_edit(self) -> None:
        row = self._chunk_list.currentRow()
        if row < 0:
            return
        chunk_id = self._chunk_list.item(row, 0).data(Qt.UserRole)
        ext = self._db.get_extraction_for_chunk(chunk_id)
        if not ext:
            QMessageBox.information(self, "No Extraction", "Run extraction first.")
            return
        edited = self._detail.toPlainText()
        try:
            json.loads(edited)  # validate
        except json.JSONDecodeError as exc:
            QMessageBox.warning(self, "Invalid JSON", f"Fix JSON before saving:\n{exc}")
            return
        self._db.update_extraction_edited(ext.id, edited)
        QMessageBox.information(self, "Saved", "Edited extraction saved.")


# ── Tab 4: Literature Matrix ──────────────────────────────────────────────────

class MatrixTab(QWidget):
    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._rows: List[Dict] = []
        self._build_ui()

    _COLUMNS = [
        ("Paper", "paper_filename"),
        ("Section", "section"),
        ("Subsection", "subsection"),
        ("Sample/Material", "sample_or_material"),
        ("Method", "analytical_method"),
        ("Compounds", "compounds"),
        ("Isotopes", "isotope_systems"),
        ("Main Result", "main_result"),
        ("Interpretation", "authors_interpretation"),
        ("Limitations", "limitations_or_uncertainties"),
        ("OI Risk", "risk_of_overinterpretation"),
    ]

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Filter by keyword…")
        self._filter_edit.textChanged.connect(self._apply_filter)
        top.addWidget(QLabel("Filter:"))
        top.addWidget(self._filter_edit)
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh)
        top.addWidget(btn_refresh)
        layout.addLayout(top)

        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels([c[0] for c in self._COLUMNS])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setWordWrap(True)
        layout.addWidget(self._table)

    def refresh(self) -> None:
        self._rows = []
        for ext in self._db.get_all_extractions():
            if ext.status != "success":
                continue
            data_str = ext.edited_json_output or ext.json_output
            try:
                data = json.loads(data_str)
            except Exception:
                continue
            # Pull source trace from chunk
            chunk = None
            for c in self._db.get_chunks_for_paper(
                self._get_paper_id_for_chunk(ext.chunk_id)
            ):
                if c.id == ext.chunk_id:
                    chunk = c
                    break
            trace = {}
            if chunk:
                try:
                    trace = json.loads(chunk.source_trace)
                except Exception:
                    pass
            row = {
                "extraction_id": ext.id,
                "paper_filename": trace.get("paper_filename", ""),
                "section": trace.get("section", ""),
                "subsection": trace.get("subsection") or "",
                "chunk_index": trace.get("chunk_index", ""),
                "model_name": ext.model_name,
                "status": ext.status,
            }
            row.update(data)
            self._rows.append(row)
        self._populate_table(self._rows)

    def _get_paper_id_for_chunk(self, chunk_id: int) -> int:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT paper_id FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
        return row["paper_id"] if row else 0

    def _populate_table(self, rows: List[Dict]) -> None:
        self._table.setRowCount(0)
        for row in rows:
            r = self._table.rowCount()
            self._table.insertRow(r)
            for col_idx, (_, key) in enumerate(self._COLUMNS):
                val = row.get(key, "")
                if isinstance(val, list):
                    val = "; ".join(str(v) for v in val)
                item = QTableWidgetItem(str(val))
                item.setData(Qt.UserRole, row.get("extraction_id"))
                self._table.setItem(r, col_idx, item)
        self._table.resizeRowsToContents()

    def _apply_filter(self, text: str) -> None:
        if not text:
            self._populate_table(self._rows)
            return
        tl = text.lower()
        filtered = [
            r for r in self._rows
            if any(tl in str(v).lower() for v in r.values())
        ]
        self._populate_table(filtered)

    def get_selected_extraction_ids(self) -> List[int]:
        ids = []
        seen = set()
        for item in self._table.selectedItems():
            eid = item.data(Qt.UserRole)
            if eid and eid not in seen:
                ids.append(eid)
                seen.add(eid)
        return ids
