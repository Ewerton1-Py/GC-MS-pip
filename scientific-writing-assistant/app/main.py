"""Entry point for the Scientific Writing Assistant."""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so "app.*" imports work
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt

    from app.database.db import Database
    from app.llm.local_model_client import OllamaClient
    from app.utils.config import get_config
    from app.utils.logger import setup_logger

    cfg = get_config()
    setup_logger("swa", level=cfg.log_level, log_file=cfg.log_file)

    # Resolve DB path relative to project root
    db_path = str(_ROOT / cfg.db_path)
    db = Database(db_path)

    client = OllamaClient()

    app = QApplication(sys.argv)
    app.setApplicationName("Scientific Writing Assistant")
    app.setOrganizationName("SWA")
    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    from app.gui.main_window import MainWindow
    window = MainWindow(db, client)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
