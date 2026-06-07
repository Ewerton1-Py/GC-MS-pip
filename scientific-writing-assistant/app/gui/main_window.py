"""Main application window — assembles all tabs."""

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QApplication, QDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QCheckBox, QMainWindow, QMessageBox, QPushButton,
    QStatusBar, QTabWidget, QVBoxLayout, QWidget, QComboBox,
)

from app.database.db import Database
from app.llm.local_model_client import OllamaClient
from app.utils.config import get_config
from app.utils.logger import get_logger, setup_logger

logger = get_logger(__name__)


class MainWindow(QMainWindow):
    def __init__(self, db: Database, client: OllamaClient) -> None:
        super().__init__()
        self._db = db
        self._client = client

        self.setWindowTitle("Scientific Writing Assistant")
        self.setMinimumSize(1100, 750)

        self._build_menu()
        self._build_tabs()
        self._build_status_bar()
        self._wire_signals()

        self._update_status()

    # ── Menu ──────────────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        act_settings = QAction("&Settings…", self)
        act_settings.triggered.connect(self._open_settings)
        file_menu.addAction(act_settings)
        file_menu.addSeparator()
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        help_menu = mb.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    # ── Tabs ──────────────────────────────────────────────────────────────

    def _build_tabs(self) -> None:
        from app.gui.paper_view import ImportTab, SectionsTab
        from app.gui.summary_view import ExtractTab, MatrixTab
        from app.gui.comparison_view import CompareTab, DraftTab, ExportTab

        self._tabs = QTabWidget()
        self.setCentralWidget(self._tabs)

        self._import_tab = ImportTab(self._db)
        self._sections_tab = SectionsTab(self._db)
        self._extract_tab = ExtractTab(self._db, self._client)
        self._matrix_tab = MatrixTab(self._db)
        self._compare_tab = CompareTab(self._db, self._client)
        self._draft_tab = DraftTab(self._db, self._client)
        self._export_tab = ExportTab(self._db)

        self._tabs.addTab(self._import_tab, "1 · Import Papers")
        self._tabs.addTab(self._sections_tab, "2 · Sections")
        self._tabs.addTab(self._extract_tab, "3 · Extract Summaries")
        self._tabs.addTab(self._matrix_tab, "4 · Literature Matrix")
        self._tabs.addTab(self._compare_tab, "5 · Compare Papers")
        self._tabs.addTab(self._draft_tab, "6 · Draft Builder")
        self._tabs.addTab(self._export_tab, "7 · Export")

        self._tabs.currentChanged.connect(self._on_tab_changed)

    def _wire_signals(self) -> None:
        self._import_tab.papers_changed.connect(self._on_papers_changed)
        self._extract_tab.extraction_done.connect(self._matrix_tab.refresh)

        # Relay selected IDs from Matrix → Compare/Draft
        self._tabs.currentChanged.connect(self._sync_selection)

    # ── Status bar ────────────────────────────────────────────────────────

    def _build_status_bar(self) -> None:
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._lbl_model = QLabel()
        self._lbl_ollama = QLabel()
        self._status_bar.addPermanentWidget(self._lbl_model)
        self._status_bar.addPermanentWidget(self._lbl_ollama)

    def _update_status(self) -> None:
        cfg = get_config()
        mode = "MOCK" if cfg.mock_mode else cfg.llm_model
        self._lbl_model.setText(f"Model: {mode}")
        available = self._client.is_available()
        status = "● Ollama: online" if available else "○ Ollama: offline"
        self._lbl_ollama.setText(status)
        self._lbl_ollama.setStyleSheet(
            "color: green;" if available else "color: red;"
        )

    # ── Slot handlers ─────────────────────────────────────────────────────

    def _on_papers_changed(self) -> None:
        self._sections_tab.refresh_papers()
        self._extract_tab.refresh_papers()
        self._update_status()

    def _on_tab_changed(self, idx: int) -> None:
        tab = self._tabs.widget(idx)
        from app.gui.summary_view import MatrixTab
        if isinstance(tab, MatrixTab):
            tab.refresh()

    def _sync_selection(self, idx: int) -> None:
        """Push selected extraction IDs from Matrix to Compare/Draft tabs."""
        from app.gui.comparison_view import CompareTab, DraftTab
        tab = self._tabs.widget(idx)
        if isinstance(tab, (CompareTab, DraftTab)):
            ids = self._matrix_tab.get_selected_extraction_ids()
            if isinstance(tab, CompareTab):
                tab.set_pending_ids(ids)
            else:
                tab.set_pending_ids(ids)

    # ── Dialogs ───────────────────────────────────────────────────────────

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self._client.model = dlg.model_name()
            self._client.mock_mode = dlg.mock_mode()
            get_config().set("llm", "model", value=dlg.model_name())
            get_config().set("llm", "mock_mode", value=dlg.mock_mode())
            self._update_status()

    def _show_about(self) -> None:
        QMessageBox.information(
            self, "About Scientific Writing Assistant",
            "<b>Scientific Writing Assistant</b><br><br>"
            "A local tool for processing scientific papers, extracting structured "
            "information, comparing literature, and generating conservative "
            "pre-writing drafts.<br><br>"
            "<b>This tool does NOT generate unsupported scientific claims.</b><br>"
            "All AI outputs must be verified against source papers before use "
            "in any manuscript.<br><br>"
            "LLM backend: Ollama (local, private).",
        )


class SettingsDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(420)
        cfg = get_config()

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._model_edit = QLineEdit(cfg.llm_model)
        form.addRow("Ollama model:", self._model_edit)

        self._url_edit = QLineEdit(cfg.llm_base_url)
        form.addRow("Ollama URL:", self._url_edit)

        self._mock_cb = QCheckBox("Mock mode (no LLM required)")
        self._mock_cb.setChecked(cfg.mock_mode)
        form.addRow("", self._mock_cb)

        layout.addLayout(form)

        # Model picker (populated from Ollama)
        layout.addWidget(QLabel("Available models (if Ollama is running):"))
        self._model_combo = QComboBox()
        try:
            client = OllamaClient(base_url=cfg.llm_base_url)
            for m in client.list_models():
                self._model_combo.addItem(m)
        except Exception:
            self._model_combo.addItem("(Ollama not available)")
        self._model_combo.currentTextChanged.connect(
            lambda t: self._model_edit.setText(t) if t and "not available" not in t else None
        )
        layout.addWidget(self._model_combo)

        btn_row = QHBoxLayout()
        btn_ok = QPushButton("OK")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addStretch()
        btn_row.addWidget(btn_ok)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

    def model_name(self) -> str:
        return self._model_edit.text().strip() or "llama3.1"

    def mock_mode(self) -> bool:
        return self._mock_cb.isChecked()
