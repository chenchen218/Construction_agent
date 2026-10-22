"""Simple click-to-define rectangle canvas for a room polygon."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget


class RoomCanvas(QWidget):
    """Click two opposite corners to define an axis-aligned room rectangle.

    Coordinates are in feet relative to a fixed scale (pixels_per_foot).
    """

    polygonChanged = Signal(list)  # list of [x, y] in feet

    def __init__(self, parent: QWidget | None = None, *, pixels_per_foot: float = 20.0):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self._ppf = pixels_per_foot
        self._corner_a: QPointF | None = None
        self._corner_b: QPointF | None = None
        self._hover: QPointF | None = None
        # Default 10×12 ft room centered-ish for a ready demo
        self.set_rectangle_feet(0.0, 0.0, 10.0, 12.0)

    def set_rectangle_feet(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self._corner_a = QPointF(x0 * self._ppf, y0 * self._ppf)
        self._corner_b = QPointF(x1 * self._ppf, y1 * self._ppf)
        self._emit_polygon()
        self.update()

    def polygon_feet(self) -> list[list[float]]:
        if self._corner_a is None or self._corner_b is None:
            return []
        x0 = min(self._corner_a.x(), self._corner_b.x()) / self._ppf
        y0 = min(self._corner_a.y(), self._corner_b.y()) / self._ppf
        x1 = max(self._corner_a.x(), self._corner_b.x()) / self._ppf
        y1 = max(self._corner_a.y(), self._corner_b.y()) / self._ppf
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    def _emit_polygon(self) -> None:
        self.polygonChanged.emit(self.polygon_feet())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if self._corner_a is None or self._corner_b is not None:
            # Start a new rectangle
            self._corner_a = pos
            self._corner_b = None
        else:
            self._corner_b = pos
            self._emit_polygon()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover = event.position()
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Atmosphere: soft grid on a cool slate ground
        painter.fillRect(self.rect(), QColor("#1e293b"))
        grid_pen = QPen(QColor("#334155"))
        grid_pen.setWidth(1)
        painter.setPen(grid_pen)
        step = int(self._ppf)
        for x in range(0, self.width(), step):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), step):
            painter.drawLine(0, y, self.width(), y)

        # Major every 5 ft
        major = QPen(QColor("#475569"))
        major.setWidth(1)
        painter.setPen(major)
        major_step = step * 5
        for x in range(0, self.width(), major_step):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), major_step):
            painter.drawLine(0, y, self.width(), y)

        a = self._corner_a
        b = self._corner_b if self._corner_b is not None else self._hover
        if a is not None and b is not None:
            rect = QRectF(a, b).normalized()
            fill = QColor("#38bdf8")
            fill.setAlpha(60)
            painter.fillRect(rect, fill)
            outline = QPen(QColor("#7dd3fc"))
            outline.setWidth(2)
            painter.setPen(outline)
            painter.drawRect(rect)

        painter.setPen(QColor("#94a3b8"))
        painter.drawText(
            12,
            22,
            "Click two opposite corners to set the room (grid = 1 ft).",
        )
        painter.end()
