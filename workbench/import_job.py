"""Background plan import with progress reporting and cooperative cancel."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QSize, QThread, Signal
from PySide6.QtGui import QImage, QImageReader
from PySide6.QtPdf import QPdfDocument


@dataclass(frozen=True)
class ImportResult:
    """Successful import payload delivered back to the UI thread."""

    path: str
    image: QImage
    width_px: int
    height_px: int
    # Suggested world size: image width maps to this many feet.
    width_ft: float
    height_ft: float


class CancelToken:
    """Thread-safe-ish cancel flag checked between import stages."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


class PlanImportWorker(QObject):
    """Loads an image or first PDF page off the UI thread.

    Emits coarse progress (0–100) between stages so the UI stays responsive
    even when decode is fast — stages also sleep briefly on tiny files so
    cancel remains observable in tests and demos.
    """

    progress = Signal(int, str)  # percent, status
    finished = Signal(object)  # ImportResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        path: str,
        *,
        width_ft: float = 40.0,
        max_edge_px: int = 4096,
        cancel_token: CancelToken | None = None,
        stage_pause_s: float = 0.05,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.path = path
        self.width_ft = float(width_ft)
        self.max_edge_px = int(max_edge_px)
        self.cancel_token = cancel_token or CancelToken()
        self.stage_pause_s = stage_pause_s

    def _check_cancel(self) -> bool:
        if self.cancel_token.cancelled:
            self.cancelled.emit()
            return True
        return False

    def _pause(self) -> None:
        if self.stage_pause_s > 0:
            time.sleep(self.stage_pause_s)

    def run(self) -> None:
        try:
            path = Path(self.path)
            if not path.is_file():
                self.failed.emit(f"File not found: {path}")
                return

            self.progress.emit(5, "Opening file…")
            self._pause()
            if self._check_cancel():
                return

            suffix = path.suffix.lower()
            if suffix == ".pdf":
                image = self._load_pdf(path)
            else:
                image = self._load_raster(path)

            if image is None:
                return  # failed/cancelled already emitted
            if self._check_cancel():
                return

            self.progress.emit(80, "Fitting plan to world units…")
            self._pause()
            if self._check_cancel():
                return

            w_px, h_px = image.width(), image.height()
            if w_px <= 0 or h_px <= 0:
                self.failed.emit("Decoded plan has empty dimensions.")
                return
            height_ft = self.width_ft * (h_px / w_px)

            self.progress.emit(100, "Import complete")
            self.finished.emit(
                ImportResult(
                    path=str(path.resolve()),
                    image=image,
                    width_px=w_px,
                    height_px=h_px,
                    width_ft=self.width_ft,
                    height_ft=height_ft,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.failed.emit(str(exc))

    def _load_raster(self, path: Path) -> QImage | None:
        self.progress.emit(20, "Reading image header…")
        self._pause()
        if self._check_cancel():
            return None

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            w, h = size.width(), size.height()
            edge = max(w, h)
            if edge > self.max_edge_px:
                scale = self.max_edge_px / edge
                reader.setScaledSize(
                    QSize(max(1, int(w * scale)), max(1, int(h * scale)))
                )

        self.progress.emit(45, "Decoding image…")
        self._pause()
        if self._check_cancel():
            return None

        image = reader.read()
        if image.isNull():
            self.failed.emit(
                f"Could not decode image ({reader.errorString() or 'unknown error'})."
            )
            return None

        self.progress.emit(65, "Preparing underlay…")
        self._pause()
        return image.convertToFormat(QImage.Format.Format_RGBA8888)

    def _load_pdf(self, path: Path) -> QImage | None:
        self.progress.emit(20, "Opening PDF…")
        self._pause()
        if self._check_cancel():
            return None

        doc = QPdfDocument()
        doc.load(str(path))
        # status may still be Loading briefly for local files
        for _ in range(50):
            if doc.status() == QPdfDocument.Status.Ready:
                break
            if doc.status() == QPdfDocument.Status.Error:
                self.failed.emit(f"PDF error: {doc.error()}")
                return None
            time.sleep(0.02)
            if self._check_cancel():
                return None
        else:
            if doc.status() != QPdfDocument.Status.Ready:
                self.failed.emit("Timed out waiting for PDF to load.")
                return None

        if doc.pageCount() < 1:
            self.failed.emit("PDF has no pages.")
            return None

        self.progress.emit(45, "Rendering PDF page…")
        self._pause()
        if self._check_cancel():
            return None

        page_size = doc.pagePointSize(0)
        # pagePointSize is in points; pick a raster scale ~150 DPI-ish.
        pt_w = max(1.0, float(page_size.width()))
        pt_h = max(1.0, float(page_size.height()))
        scale = min(self.max_edge_px / pt_w, self.max_edge_px / pt_h, 2.0)
        target = QSize(max(1, int(pt_w * scale)), max(1, int(pt_h * scale)))
        image = doc.render(0, target)
        if image is None or image.isNull():
            self.failed.emit("PDF page render returned an empty image.")
            return None

        self.progress.emit(65, "Preparing underlay…")
        self._pause()
        return image.convertToFormat(QImage.Format.Format_RGBA8888)


def start_plan_import(
    path: str,
    *,
    width_ft: float = 40.0,
    cancel_token: CancelToken | None = None,
    stage_pause_s: float = 0.05,
) -> tuple[QThread, PlanImportWorker, CancelToken]:
    """Spin up a worker thread for ``path``. Caller must connect signals."""
    token = cancel_token or CancelToken()
    thread = QThread()
    worker = PlanImportWorker(
        path,
        width_ft=width_ft,
        cancel_token=token,
        stage_pause_s=stage_pause_s,
    )
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    worker.cancelled.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    return thread, worker, token
