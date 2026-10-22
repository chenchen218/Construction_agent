"""Launch the workbench GUI: python -m workbench"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from workbench.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Construction Estimating Workbench")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
