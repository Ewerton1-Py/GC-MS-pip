"""Entry point — run with: python app/main.py"""

import sys
from pathlib import Path

# Make sure "app.*" imports resolve from the project root
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt

    from app.database.db import Database
    from app.utils.config import get_config
    from app.utils.logger import setup_logger

    cfg = get_config()
    setup_logger("swa", level=cfg.log_level, log_file=cfg.log_file)

    db_path = str(_ROOT / cfg.db_path)
    db = Database(db_path)

    app = QApplication(sys.argv)
    app.setApplicationName("Scientific Writing Assistant")
    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    from app.gui.main_window import MainWindow
    window = MainWindow(db)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
