"""Launch workbench, run estimate, save a window screenshot, then quit."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from workbench.main_window import MainWindow

# Prefer PROJECT_STORE_MEDIA, else sibling store media if running from Context app/,
# else ./room-flooring-demo.png next to project.
_DEFAULT_STORE = Path(
    "/Users/chenyangli/Library/Application Support/Cursor/AgentStores/"
    "cursor_agent_stores/bc-f7edc363-996d-444a-83b7-a5eb25a987dc/files/media/"
    "room-flooring-demo.png"
)


def _out_path() -> Path:
    env = os.environ.get("DEMO_SCREENSHOT_PATH")
    if env:
        return Path(env)
    # Context app/ layout: app/scripts -> ../media
    candidate = Path(__file__).resolve().parents[2] / "media" / "room-flooring-demo.png"
    if candidate.parent.is_dir() and candidate.parent.name == "media":
        return candidate
    if _DEFAULT_STORE.parent.is_dir():
        return _DEFAULT_STORE
    return Path(__file__).resolve().parents[1] / "room-flooring-demo.png"


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    out = _out_path()

    def shoot_and_quit() -> None:
        window._on_estimate()  # noqa: SLF001 — demo harness
        app.processEvents()
        out.parent.mkdir(parents=True, exist_ok=True)
        pix = window.grab()
        ok = pix.save(str(out), "PNG")
        print(f"saved={ok} path={out} size={pix.width()}x{pix.height()}")
        app.quit()

    QTimer.singleShot(800, shoot_and_quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
