"""Background plan import: progress, cancel, and underlay model."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication

from workbench.import_job import CancelToken, ImportResult, PlanImportWorker
from workbench.plan import PlanUnderlay
from workbench.rooms import RoomDocument


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_test_png(path: Path, w: int = 80, h: int = 40) -> None:
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(QColor("#cbd5e1"))
    assert image.save(str(path), "PNG")


def _run_worker(worker: PlanImportWorker, *, timeout_ms: int = 5000) -> dict:
    """Drive a worker synchronously on the current thread with a local event loop."""
    state: dict = {"result": None, "error": None, "cancelled": False, "progress": []}

    loop = QEventLoop()

    def on_progress(pct: int, msg: str) -> None:
        state["progress"].append((pct, msg))

    def on_finished(result: object) -> None:
        state["result"] = result
        loop.quit()

    def on_failed(msg: str) -> None:
        state["error"] = msg
        loop.quit()

    def on_cancelled() -> None:
        state["cancelled"] = True
        loop.quit()

    worker.progress.connect(on_progress)
    worker.finished.connect(on_finished)
    worker.failed.connect(on_failed)
    worker.cancelled.connect(on_cancelled)

    QTimer.singleShot(0, worker.run)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    # Flush deleteLater / deferred events
    QCoreApplication.processEvents()
    return state


def test_plan_underlay_bounds():
    plan = PlanUnderlay(
        source_path="/tmp/plan.png",
        width_ft=40.0,
        height_ft=20.0,
        origin_x=2.0,
        origin_y=1.0,
    )
    assert plan.bounds == (2.0, 1.0, 42.0, 21.0)


def test_document_stores_plan():
    doc = RoomDocument.demo()
    assert doc.plan is None
    plan = PlanUnderlay(source_path="x.png", width_ft=40.0, height_ft=20.0)
    doc.set_plan(plan)
    assert doc.plan is plan
    doc.set_plan(None)
    assert doc.plan is None


def test_import_png_reports_progress_and_result(qapp, tmp_path):
    png = tmp_path / "sheet.png"
    _write_test_png(png, 100, 50)
    worker = PlanImportWorker(
        str(png), width_ft=40.0, stage_pause_s=0.0, max_edge_px=512
    )
    state = _run_worker(worker)
    assert state["error"] is None
    assert state["cancelled"] is False
    assert isinstance(state["result"], ImportResult)
    result = state["result"]
    assert result.width_ft == pytest.approx(40.0)
    assert result.height_ft == pytest.approx(20.0)
    assert result.image.width() == 100
    assert result.image.height() == 50
    assert state["progress"]
    assert state["progress"][-1][0] == 100


def test_import_cancel_mid_progress(qapp, tmp_path):
    png = tmp_path / "sheet.png"
    _write_test_png(png, 200, 100)
    token = CancelToken()
    worker = PlanImportWorker(
        str(png), width_ft=40.0, cancel_token=token, stage_pause_s=0.0
    )

    state: dict = {"result": None, "error": None, "cancelled": False, "progress": []}
    loop = QEventLoop()

    def on_progress(pct: int, msg: str) -> None:
        state["progress"].append((pct, msg))
        # Cooperative cancel after the first stage report.
        if pct >= 5:
            token.cancel()

    worker.progress.connect(on_progress)
    worker.finished.connect(lambda r: (state.update(result=r), loop.quit()))
    worker.failed.connect(lambda m: (state.update(error=m), loop.quit()))
    worker.cancelled.connect(lambda: (state.update(cancelled=True), loop.quit()))
    QTimer.singleShot(0, worker.run)
    QTimer.singleShot(3000, loop.quit)
    loop.exec()

    assert state["cancelled"] is True
    assert state["result"] is None
    assert state["error"] is None


def test_import_missing_file(qapp, tmp_path):
    worker = PlanImportWorker(
        str(tmp_path / "missing.png"), stage_pause_s=0.0
    )
    state = _run_worker(worker)
    assert state["error"]
    assert "not found" in state["error"].lower()
