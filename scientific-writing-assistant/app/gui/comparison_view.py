"""
Tab 5 – Compare Papers
Tab 6 – Draft Builder
Tab 7 – Export
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTextBrowser, QTextEdit, QVBoxLayout,
    QWidget,
)

from app.database.db import Database
from app.database.models import Draft
from app.export.export_csv import export_matrix_csv
from app.export.export_markdown import export_summaries_md, export_comparison_md
from app.llm.local_model_client import OllamaClient
from app.llm.prompts import comparison_prompt, manuscript_draft_prompt
from app.llm.validators import validate_comparison_json
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Workers ───────────────────────────────────────────────────────────────────

class CompareWorker(QThread):
    finished = Signal(str, dict)   # (raw_text, parsed_dict)
    error = Signal(str)

    def __init__(
        self,
        records: List[Dict],
        client: OllamaClient,
        topic: str = "",
    ) -> None:
        super().__init__()
        self._records = records
        self._client = client
        self._topic = topic

    def run(self) -> None:
        try:
            prompt = comparison_prompt(self._records, self._topic or None)
            raw = self._client.generate(prompt)
            ok, parsed, err = validate_comparison_json(raw)
            if ok and parsed:
                self.finished.emit(raw, parsed)
            else:
                self.finished.emit(raw, {})
        except Exception as exc:
            logger.exception("Compare worker error")
            self.error.emit(str(exc))


class DraftWorker(QThread):
    finished = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        records: List[Dict],
        client: OllamaClient,
        section_type: str,
        topic: str,
    ) -> None:
        super().__init__()
        self._records = records
        self._client = client
        self._section_type = section_type
        self._topic = topic

    def run(self) -> None:
        try:
            prompt = manuscript_draft_prompt(
                self._records,
                section_type=self._section_type,
                topic=self._topic or None,
            )
            text = self._client.generate(prompt)
            self.finished.emit(text)
        except Exception as exc:
            logger.exception("Draft worker error")
            self.error.emit(str(exc))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_extraction_records(db: Database, ids: List[int]) -> List[Dict]:
    """Fetch and enrich extraction records with source trace."""
    extractions = db.get_extractions_by_ids(ids)
    records = []
    for ext in extractions:
        data_str = ext.edited_json_output or ext.json_output
        try:
            data = json.loads(data_str)
        except Exception:
            data = {}
        chunk = _get_chunk(db, ext.chunk_id)
        trace = {}
        if chunk:
            try:
                trace = json.loads(chunk.source_trace)
            except Exception:
                pass
        record = {
            "paper_filename": trace.get("paper_filename", "unknown"),
            "section": trace.get("section", ""),
            "subsection": trace.get("subsection"),
            "chunk_index": trace.get("chunk_index", ""),
        }
        record.update(data)
        records.append(record)
    return records


def _get_chunk(db: Database, chunk_id: int):
    chunks = db.get_chunks_for_paper(0)  # fallback
    with db.connection() as conn:
        row = conn.execute(
            "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
    if row:
        from app.database.models import Chunk
        return Chunk(
            id=row["id"], paper_id=row["paper_id"], section_id=row["section_id"],
            subsection_name=row["subsection_name"], chunk_index=row["chunk_index"],
            text=row["text"], source_trace=row["source_trace"],
        )
    return None


# ── Tab 5: Compare Papers ─────────────────────────────────────────────────────

class CompareTab(QWidget):
    def __init__(self, db: Database, client: OllamaClient, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._client = client
        self._worker: Optional[CompareWorker] = None
        self._last_comparison: Dict = {}
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(
            "Select extraction records from the Literature Matrix, "
            "then click Compare."
        ))

        top = QHBoxLayout()
        top.addWidget(QLabel("Manuscript topic (optional):"))
        self._topic = QLineEdit()
        self._topic.setPlaceholderText("e.g. carbonyl compounds in CM chondrites")
        top.addWidget(self._topic)
        top.addStretch()
        self._btn_compare = QPushButton("Compare Selected Records")
        self._btn_compare.clicked.connect(self._run_compare)
        top.addWidget(self._btn_compare)
        layout.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        self._output = QTextBrowser()
        self._output.setPlaceholderText("Comparison output will appear here.")
        layout.addWidget(self._output)

        btn_row = QHBoxLayout()
        btn_export = QPushButton("Export Comparison (Markdown)")
        btn_export.clicked.connect(self._export_md)
        btn_row.addWidget(btn_export)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    def compare_with_ids(self, ids: List[int]) -> None:
        """Called from main window when user clicks Compare from Matrix tab."""
        if not ids:
            QMessageBox.information(
                self, "No Selection",
                "Select rows in the Literature Matrix tab first."
            )
            return
        records = _load_extraction_records(self._db, ids)
        self._start_compare(records)

    def _run_compare(self) -> None:
        # Use IDs stored by main window
        ids = self._pending_ids if hasattr(self, "_pending_ids") else []
        if not ids:
            QMessageBox.information(
                self, "No Records",
                "Select records in the Literature Matrix tab, then switch here."
            )
            return
        self.compare_with_ids(ids)

    def set_pending_ids(self, ids: List[int]) -> None:
        self._pending_ids = ids

    def _start_compare(self, records: List[Dict]) -> None:
        if not records:
            return
        self._btn_compare.setEnabled(False)
        self._progress.setVisible(True)

        self._worker = CompareWorker(records, self._client, self._topic.text())
        self._worker.finished.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_done(self, raw: str, parsed: dict) -> None:
        self._btn_compare.setEnabled(True)
        self._progress.setVisible(False)
        self._last_comparison = parsed

        if parsed:
            lines = ["## Comparison Report\n"]
            for key, label in [
                ("common_findings", "**Common Findings:**"),
                ("conflicting_findings", "**Conflicting Findings:**"),
                ("methodological_differences", "**Methodological Differences:**"),
                ("analyte_differences", "**Analyte Differences:**"),
                ("isotope_differences", "**Isotope Differences:**"),
            ]:
                items = parsed.get(key, [])
                if items:
                    lines.append(f"\n{label}")
                    for item in items:
                        lines.append(f"• {item}")
            lines.append(
                f"\n**Confidence:** {parsed.get('confidence_level', 'N/A')} "
                f"— {parsed.get('confidence_notes', '')}"
            )
            lines.append(
                f"\n**Relevance:** {parsed.get('relevance_to_manuscript', 'N/A')}"
            )
            self._output.setMarkdown("\n".join(lines))
        else:
            self._output.setPlainText(
                "⚠ Could not parse structured comparison.\n\nRaw output:\n" + raw
            )

    def _on_error(self, msg: str) -> None:
        self._btn_compare.setEnabled(True)
        self._progress.setVisible(False)
        QMessageBox.critical(self, "Compare Error", msg)

    def _export_md(self) -> None:
        if not self._last_comparison:
            QMessageBox.information(self, "Nothing to Export", "Run a comparison first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Comparison", "comparison.md", "Markdown (*.md)"
        )
        if path:
            export_comparison_md(self._last_comparison, path)
            QMessageBox.information(self, "Saved", f"Comparison saved to:\n{path}")


# ── Tab 6: Draft Builder ──────────────────────────────────────────────────────

class DraftTab(QWidget):
    def __init__(self, db: Database, client: OllamaClient, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._client = client
        self._worker: Optional[DraftWorker] = None
        self._pending_ids: List[int] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(
            "<b>Step 1:</b> Select rows in the Literature Matrix tab.<br>"
            "<b>Step 2:</b> Return here and click Generate Draft Paragraph."
        ))

        form = QFormLayout()
        self._topic = QLineEdit()
        self._topic.setPlaceholderText("e.g. δ13C values of carbonyl compounds in carbonaceous chondrites")
        form.addRow("Topic / context:", self._topic)

        self._section_combo = QComboBox()
        for s in ["Results and Discussion", "Results", "Discussion", "Introduction", "Conclusion"]:
            self._section_combo.addItem(s)
        form.addRow("Manuscript section:", self._section_combo)
        layout.addFormLayout(form) if hasattr(layout, "addFormLayout") else layout.addLayout(form)

        self._lbl_selection = QLabel("0 extraction records selected.")
        layout.addWidget(self._lbl_selection)

        btn_row = QHBoxLayout()
        self._btn_generate = QPushButton("Generate Draft Paragraph")
        self._btn_generate.clicked.connect(self._generate)
        btn_row.addWidget(self._btn_generate)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        btn_row.addWidget(self._progress)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        layout.addWidget(QLabel(
            "<i>⚠ Conservative hedged language will be used. "
            "All outputs must be checked against source papers.</i>"
        ))

        self._draft_out = QTextEdit()
        self._draft_out.setPlaceholderText("Generated draft will appear here.")
        layout.addWidget(self._draft_out)

        save_row = QHBoxLayout()
        btn_save = QPushButton("Save Draft to DB")
        btn_save.clicked.connect(self._save_draft)
        save_row.addWidget(btn_save)
        btn_docx = QPushButton("Export to DOCX")
        btn_docx.clicked.connect(self._export_docx)
        save_row.addWidget(btn_docx)
        save_row.addStretch()
        layout.addLayout(save_row)

    def set_pending_ids(self, ids: List[int]) -> None:
        self._pending_ids = ids
        self._lbl_selection.setText(f"{len(ids)} extraction record(s) selected.")

    def _generate(self) -> None:
        if not self._pending_ids:
            QMessageBox.information(
                self, "No Records",
                "Select rows in the Literature Matrix tab first."
            )
            return
        records = _load_extraction_records(self._db, self._pending_ids)
        if not records:
            return

        self._btn_generate.setEnabled(False)
        self._progress.setVisible(True)
        topic = self._topic.text()
        section = self._section_combo.currentText()

        self._worker = DraftWorker(records, self._client, section, topic)
        self._worker.finished.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_done(self, text: str) -> None:
        self._btn_generate.setEnabled(True)
        self._progress.setVisible(False)
        self._draft_out.setPlainText(text)

    def _on_error(self, msg: str) -> None:
        self._btn_generate.setEnabled(True)
        self._progress.setVisible(False)
        QMessageBox.critical(self, "Draft Error", msg)

    def _save_draft(self) -> None:
        text = self._draft_out.toPlainText().strip()
        if not text:
            return
        title = self._topic.text() or f"Draft {datetime.now():%Y-%m-%d %H:%M}"
        draft = Draft(
            title=title,
            selected_extraction_ids=json.dumps(self._pending_ids),
            draft_text=text,
        )
        self._db.insert_draft(draft)
        QMessageBox.information(self, "Saved", f"Draft saved: "{title}"")

    def _export_docx(self) -> None:
        text = self._draft_out.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "Empty", "Generate a draft first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Draft", "draft.docx", "Word Document (*.docx)"
        )
        if not path:
            return
        try:
            from app.export.export_docx import export_draft_docx
            export_draft_docx(
                draft_text=text,
                output_path=path,
                title=self._topic.text() or "Draft",
            )
            QMessageBox.information(self, "Saved", f"Draft exported to:\n{path}")
        except ImportError as exc:
            QMessageBox.warning(self, "Missing Dependency", str(exc))


# ── Tab 7: Export ─────────────────────────────────────────────────────────────

class ExportTab(QWidget):
    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Export Options</h3>"))

        # CSV
        csv_group = QGroupBox("Literature Matrix")
        csv_l = QVBoxLayout(csv_group)
        csv_l.addWidget(QLabel("Export all successful extractions as CSV."))
        btn_csv = QPushButton("Export to CSV…")
        btn_csv.clicked.connect(self._export_csv)
        csv_l.addWidget(btn_csv)
        layout.addWidget(csv_group)

        # Markdown
        md_group = QGroupBox("Extraction Summaries")
        md_l = QVBoxLayout(md_group)
        md_l.addWidget(QLabel("Export all summaries as a Markdown document."))
        btn_md = QPushButton("Export to Markdown…")
        btn_md.clicked.connect(self._export_md)
        md_l.addWidget(btn_md)
        layout.addWidget(md_group)

        # JSON
        json_group = QGroupBox("Raw JSON")
        json_l = QVBoxLayout(json_group)
        json_l.addWidget(QLabel("Export all extraction records as JSON."))
        btn_json = QPushButton("Export to JSON…")
        btn_json.clicked.connect(self._export_json)
        json_l.addWidget(btn_json)
        layout.addWidget(json_group)

        layout.addStretch()

        layout.addWidget(QLabel(
            "<i>⚠ Exported data is AI-generated. "
            "All content must be verified against source papers.</i>"
        ))

    def _collect_rows(self) -> List[Dict]:
        rows = []
        for ext in self._db.get_all_extractions():
            if ext.status != "success":
                continue
            data_str = ext.edited_json_output or ext.json_output
            try:
                data = json.loads(data_str)
            except Exception:
                continue
            chunk = _get_chunk(self._db, ext.chunk_id)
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
            rows.append(row)
        return rows

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", "literature_matrix.csv", "CSV (*.csv)"
        )
        if not path:
            return
        rows = self._collect_rows()
        if not rows:
            QMessageBox.information(self, "No Data", "No successful extractions to export.")
            return
        export_matrix_csv(rows, path)
        QMessageBox.information(self, "Saved", f"CSV exported:\n{path}")

    def _export_md(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Markdown", "summaries.md", "Markdown (*.md)"
        )
        if not path:
            return
        rows = self._collect_rows()
        if not rows:
            QMessageBox.information(self, "No Data", "No successful extractions to export.")
            return
        export_summaries_md(rows, path)
        QMessageBox.information(self, "Saved", f"Markdown exported:\n{path}")

    def _export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save JSON", "extractions.json", "JSON (*.json)"
        )
        if not path:
            return
        rows = self._collect_rows()
        Path(path).write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        QMessageBox.information(self, "Saved", f"JSON exported:\n{path}")
