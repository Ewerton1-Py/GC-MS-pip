"""
Tab 1 – Import Papers
Tab 2 – Sections
"""

import json
import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
    QWidget, QCheckBox, QProgressBar,
)

from app.database.db import Database
from app.database.models import Paper, Section
from app.ingestion.pdf_loader import load_pdf, PDFLoadError
from app.ingestion.text_cleaner import clean_text
from app.ingestion.section_detector import detect_sections, DetectedSection
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Worker thread for PDF ingestion ──────────────────────────────────────────

class IngestWorker(QThread):
    progress = Signal(str)
    paper_done = Signal(int, str)   # paper_id, filename
    finished = Signal()
    error = Signal(str)

    def __init__(self, paths: List[str], db: Database) -> None:
        super().__init__()
        self._paths = paths
        self._db = db

    def run(self) -> None:
        for path in self._paths:
            filename = Path(path).name
            try:
                self.progress.emit(f"Loading {filename}…")
                data = load_pdf(path)
                cleaned = clean_text(data["raw_text"])

                paper = Paper(
                    filename=data["filename"],
                    path=data["path"],
                    title=data["title"],
                    raw_text=cleaned,
                    page_count=data["page_count"],
                )
                paper_id = self._db.insert_paper(paper)

                self.progress.emit(f"Detecting sections in {filename}…")
                sections = detect_sections(cleaned)
                for sec in sections:
                    from app.database.models import Section as SecModel
                    s = SecModel(
                        paper_id=paper_id,
                        section_name=sec.name,
                        start_char=sec.start_char,
                        end_char=sec.end_char,
                        text=sec.text,
                    )
                    self._db.insert_section(s)

                self.paper_done.emit(paper_id, filename)
            except PDFLoadError as exc:
                self.error.emit(f"{filename}: {exc}")
            except Exception as exc:
                logger.exception(f"Unexpected error importing {filename}")
                self.error.emit(f"{filename}: {exc}")
        self.finished.emit()


# ── Tab 1: Import Papers ──────────────────────────────────────────────────────

class ImportTab(QWidget):
    papers_changed = Signal()

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._worker: Optional[IngestWorker] = None
        self._build_ui()
        self._refresh_table()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Toolbar
        bar = QHBoxLayout()
        self._btn_import = QPushButton("Import PDF(s)…")
        self._btn_import.setToolTip("Select one or more PDF files to import")
        self._btn_import.clicked.connect(self._import_pdfs)
        bar.addWidget(self._btn_import)

        self._btn_delete = QPushButton("Remove Selected")
        self._btn_delete.clicked.connect(self._delete_selected)
        self._btn_delete.setEnabled(False)
        bar.addWidget(self._btn_delete)

        bar.addStretch()
        self._lbl_status = QLabel("")
        bar.addWidget(self._lbl_status)
        layout.addLayout(bar)

        # Progress
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        # Table
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            ["Filename", "Title", "Pages", "Sections", "Status"]
        )
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.itemSelectionChanged.connect(
            lambda: self._btn_delete.setEnabled(
                bool(self._table.selectedItems())
            )
        )
        layout.addWidget(self._table)

    def _import_pdfs(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select PDF files", "", "PDF Files (*.pdf)"
        )
        if not paths:
            return

        self._btn_import.setEnabled(False)
        self._progress.setVisible(True)
        self._lbl_status.setText("Importing…")

        self._worker = IngestWorker(paths, self._db)
        self._worker.progress.connect(self._lbl_status.setText)
        self._worker.paper_done.connect(self._on_paper_done)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_paper_done(self, paper_id: int, filename: str) -> None:
        self._refresh_table()
        self.papers_changed.emit()

    def _on_error(self, msg: str) -> None:
        QMessageBox.warning(self, "Import Error", msg)

    def _on_finished(self) -> None:
        self._btn_import.setEnabled(True)
        self._progress.setVisible(False)
        self._lbl_status.setText("Import complete.")

    def _delete_selected(self) -> None:
        rows = {idx.row() for idx in self._table.selectedIndexes()}
        if not rows:
            return
        reply = QMessageBox.question(
            self, "Confirm Remove",
            f"Remove {len(rows)} paper(s) and all their extracted data?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        for row in sorted(rows, reverse=True):
            paper_id_item = self._table.item(row, 0)
            if paper_id_item:
                paper_id = paper_id_item.data(Qt.UserRole)
                if paper_id:
                    self._db.delete_paper(paper_id)
            self._table.removeRow(row)
        self.papers_changed.emit()

    def _refresh_table(self) -> None:
        papers = self._db.get_all_papers()
        self._table.setRowCount(0)
        for paper in papers:
            sections = self._db.get_sections_for_paper(paper.id)
            row = self._table.rowCount()
            self._table.insertRow(row)
            item = QTableWidgetItem(paper.filename)
            item.setData(Qt.UserRole, paper.id)
            self._table.setItem(row, 0, item)
            self._table.setItem(row, 1, QTableWidgetItem(paper.title or ""))
            self._table.setItem(row, 2, QTableWidgetItem(str(paper.page_count)))
            section_names = ", ".join(s.section_name for s in sections)
            self._table.setItem(row, 3, QTableWidgetItem(section_names))
            self._table.setItem(row, 4, QTableWidgetItem("Imported"))


# ── Tab 2: Sections ───────────────────────────────────────────────────────────

class SectionsTab(QWidget):
    """Select a paper, view detected sections, preview text."""

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # Left panel: paper list + section tree
        left = QWidget()
        left_layout = QVBoxLayout(left)

        left_layout.addWidget(QLabel("<b>Papers</b>"))
        self._paper_list = QListWidget()
        self._paper_list.currentItemChanged.connect(self._on_paper_selected)
        left_layout.addWidget(self._paper_list)

        left_layout.addWidget(QLabel("<b>Sections</b> (check to include in extraction)"))
        self._section_tree = QTreeWidget()
        self._section_tree.setHeaderLabels(["Section", "Chars"])
        self._section_tree.itemClicked.connect(self._on_section_clicked)
        left_layout.addWidget(self._section_tree)

        btn_row = QHBoxLayout()
        btn_all = QPushButton("Select Priority")
        btn_all.setToolTip("Check Results, Discussion, Results and Discussion")
        btn_all.clicked.connect(self._select_priority)
        btn_none = QPushButton("Uncheck All")
        btn_none.clicked.connect(self._uncheck_all)
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        left_layout.addLayout(btn_row)

        splitter.addWidget(left)

        # Right panel: text preview
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("<b>Section Text Preview</b>"))
        self._preview = QTextBrowser()
        self._preview.setReadOnly(True)
        right_layout.addWidget(self._preview)
        splitter.addWidget(right)

        splitter.setSizes([320, 680])

    def refresh_papers(self) -> None:
        self._paper_list.clear()
        for paper in self._db.get_all_papers():
            item = QListWidgetItem(paper.filename)
            item.setData(Qt.UserRole, paper.id)
            self._paper_list.addItem(item)

    def _on_paper_selected(self, current, _previous) -> None:
        if not current:
            return
        paper_id = current.data(Qt.UserRole)
        self._populate_sections(paper_id)

    def _populate_sections(self, paper_id: int) -> None:
        self._section_tree.clear()
        config = get_config()
        priority = [p.lower() for p in config.priority_sections]
        sections = self._db.get_sections_for_paper(paper_id)

        for sec in sections:
            item = QTreeWidgetItem([sec.section_name, str(len(sec.text))])
            item.setData(0, Qt.UserRole, sec.id)
            item.setData(1, Qt.UserRole, sec.text)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            is_priority = any(p in sec.section_name.lower() for p in priority)
            item.setCheckState(0, Qt.Checked if is_priority else Qt.Unchecked)
            self._section_tree.addTopLevelItem(item)

        self._section_tree.expandAll()

    def _on_section_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        text = item.data(1, Qt.UserRole) or ""
        self._preview.setPlainText(text[:5000] + ("…" if len(text) > 5000 else ""))

    def _select_priority(self) -> None:
        config = get_config()
        priority = [p.lower() for p in config.priority_sections]
        for i in range(self._section_tree.topLevelItemCount()):
            item = self._section_tree.topLevelItem(i)
            name = item.text(0).lower()
            item.setCheckState(
                0, Qt.Checked if any(p in name for p in priority) else Qt.Unchecked
            )

    def _uncheck_all(self) -> None:
        for i in range(self._section_tree.topLevelItemCount()):
            self._section_tree.topLevelItem(i).setCheckState(0, Qt.Unchecked)

    def get_selected_section_ids(self) -> List[int]:
        ids = []
        for i in range(self._section_tree.topLevelItemCount()):
            item = self._section_tree.topLevelItem(i)
            if item.checkState(0) == Qt.Checked:
                sec_id = item.data(0, Qt.UserRole)
                if sec_id is not None:
                    ids.append(sec_id)
        return ids
