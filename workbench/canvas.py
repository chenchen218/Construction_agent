"""Zoomable plan canvas with OpenGL-batched primitives, layers, and rooms."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QImage,
    QKeyEvent,
    QMatrix4x4,
    QMouseEvent,
    QPainter,
    QPen,
    QSurfaceFormat,
    QWheelEvent,
)
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from workbench.primitives import PrimitiveStore
from workbench.rooms import Room, RoomDocument

# Avoid partial GL updates that leave HUD text trails on macOS.
_UPDATE_BEHAVIOR = QOpenGLWidget.UpdateBehavior.NoPartialUpdate

_PALETTE = (
    QColor("#38bdf8"),
    QColor("#a78bfa"),
    QColor("#34d399"),
    QColor("#fb923c"),
    QColor("#f472b6"),
)

_VERT = """
#version 330 core
layout(location = 0) in vec2 a_pos;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 0.0, 1.0);
}
"""

_FRAG = """
#version 330 core
uniform vec4 u_color;
out vec4 fragColor;
void main() {
    fragColor = u_color;
}
"""


def _configure_surface_format() -> None:
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)


_configure_surface_format()


class RoomCanvas(QOpenGLWidget):
    """2D plan view: OpenGL line batches + QPainter rooms/plan UI.

    Left-click: select / two-corner redraw of the selected room.
    Middle-drag or Alt+left-drag: pan the view.
    Shift+left-drag: move the plan underlay.
    Wheel: zoom toward cursor.
    """

    documentChanged = Signal()
    selectionChanged = Signal()
    rectangleCommitted = Signal(str, tuple, tuple)
    viewChanged = Signal()
    statsChanged = Signal(str)

    def __init__(
        self,
        parent=None,
        *,
        pixels_per_foot: float = 20.0,
        document: RoomDocument | None = None,
    ):
        super().__init__(parent)
        self.setUpdateBehavior(_UPDATE_BEHAVIOR)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._base_ppf = pixels_per_foot
        self._zoom = 1.0
        self._pan = QPointF(24.0, 24.0)
        self.document = document or RoomDocument.demo()
        self._plan_image: QImage | None = None
        self._draft_a_world: tuple[float, float] | None = None
        self._hover_screen: QPointF | None = None
        self._panning = False
        self._pan_last: QPointF | None = None
        self._dragging_plan = False
        self._plan_drag_last_world: tuple[float, float] | None = None

        self.primitives = PrimitiveStore()
        self._show_primitives = True
        self._last_stats = "primitives: 0"
        self._gl_ready = False
        self._program: QOpenGLShaderProgram | None = None
        self._vbo: QOpenGLBuffer | None = None
        self._vbo_vertex_count = 0

    @property
    def ppf(self) -> float:
        return self._base_ppf * self._zoom

    def set_document(self, document: RoomDocument) -> None:
        self.document = document
        self._draft_a_world = None
        if document.plan is None:
            self._plan_image = None
        self.documentChanged.emit()
        self.selectionChanged.emit()
        self.update()

    def set_plan_image(self, image: QImage | None) -> None:
        self._plan_image = None if image is None or image.isNull() else image
        self.documentChanged.emit()
        self.update()

    def clear_plan(self) -> None:
        self.document.set_plan(None)
        self._plan_image = None
        self.documentChanged.emit()
        self.update()

    def set_primitives(self, store: PrimitiveStore, *, show: bool = True) -> None:
        self.primitives = store
        self._show_primitives = show
        self._upload_all_primitives_to_gpu()
        self.update()

    def clear_primitives(self) -> None:
        self.primitives.clear()
        self._vbo_vertex_count = 0
        self._last_stats = "primitives: 0"
        self.statsChanged.emit(self._last_stats)
        self.update()

    def rooms(self) -> list[Room]:
        return list(self.document.rooms)

    def selected_room(self) -> Room | None:
        return self.document.selected()

    def select_room(self, room_id: str | None) -> None:
        self.document.select(room_id)
        self._draft_a_world = None
        self.selectionChanged.emit()
        self.update()

    def zoom_reset(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(24.0, 24.0)
        self.viewChanged.emit()
        self.update()

    def fit_world_rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        margin: float = 0.08,
    ) -> None:
        """Zoom/pan so the world AABB fills the widget (with a small margin)."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        world_w = max(xb - xa, 1e-3)
        world_h = max(yb - ya, 1e-3)
        view_w = max(self.width(), 1)
        view_h = max(self.height(), 1)
        # Leave margin on each side.
        usable_w = view_w * (1.0 - 2.0 * margin)
        usable_h = view_h * (1.0 - 2.0 * margin)
        zoom_x = usable_w / (world_w * self._base_ppf)
        zoom_y = usable_h / (world_h * self._base_ppf)
        self._zoom = max(0.05, min(8.0, min(zoom_x, zoom_y)))
        # Center the rect in the widget.
        screen_w = world_w * self.ppf
        screen_h = world_h * self.ppf
        self._pan = QPointF(
            (view_w - screen_w) * 0.5 - xa * self.ppf,
            (view_h - screen_h) * 0.5 - ya * self.ppf,
        )
        self.viewChanged.emit()
        self.update()

    def fit_plan(self) -> None:
        """Frame the imported plan underlay, if any."""
        self._draft_a_world = None
        plan = self.document.plan
        if plan is None:
            self.zoom_reset()
            return
        x0, y0, x1, y1 = plan.bounds
        self.fit_world_rect(x0, y0, x1, y1)

    def _world_to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(x * self.ppf + self._pan.x(), y * self.ppf + self._pan.y())

    def _screen_to_world(self, pos: QPointF) -> tuple[float, float]:
        return (
            (pos.x() - self._pan.x()) / self.ppf,
            (pos.y() - self._pan.y()) / self.ppf,
        )

    def _room_rect_screen(self, room: Room) -> QRectF:
        a = self._world_to_screen(room.x0, room.y0)
        b = self._world_to_screen(room.x1, room.y1)
        return QRectF(a, b).normalized()

    def _hit_test(self, pos: QPointF) -> str | None:
        for room in reversed(self.document.visible_rooms()):
            if self._room_rect_screen(room).contains(pos):
                return room.id
        return None

    def initializeGL(self) -> None:
        self._program = QOpenGLShaderProgram(self)
        if not self._program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Vertex, _VERT
        ):
            self._program = None
            return
        if not self._program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, _FRAG
        ):
            self._program = None
            return
        if not self._program.link():
            self._program = None
            return
        self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._vbo.create()
        self._gl_ready = True
        self._upload_all_primitives_to_gpu()

    def _upload_all_primitives_to_gpu(self) -> None:
        if not self._gl_ready or self._vbo is None or self._program is None:
            return
        if self.primitives.count == 0:
            self._vbo_vertex_count = 0
            return
        # Upload full soup once; viewport culling selects a draw range via CPU index
        # gather into a dynamic buffer each frame for large N.
        packed = self.primitives.packed_xy_for_indices(
            np.arange(self.primitives.count, dtype=np.int64)
        )
        self._vbo.bind()
        self._vbo.allocate(packed.tobytes(), packed.nbytes)
        self._vbo.release()
        self._vbo_vertex_count = int(packed.shape[0])

    def _detail_visible(self) -> bool:
        layer = self.document.layer_by_id("detail")
        return True if layer is None else layer.visible

    def _mvp_matrix(self) -> QMatrix4x4:
        """Map world feet → clip space using current pan/zoom and widget size."""
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        ppf = self.ppf
        sx = 2.0 * ppf / w
        sy = -2.0 * ppf / h
        tx = 2.0 * self._pan.x() / w - 1.0
        ty = 1.0 - 2.0 * self._pan.y() / h
        # Row-major ctor; Qt uploads column-major to GL.
        return QMatrix4x4(
            sx,
            0.0,
            0.0,
            tx,
            0.0,
            sy,
            0.0,
            ty,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )

    def paintGL(self) -> None:
        t0 = time.perf_counter()
        gl = self.context().functions()
        gl.glClearColor(0.118, 0.161, 0.231, 1.0)  # #1e293b
        gl.glClear(0x00004000)  # GL_COLOR_BUFFER_BIT

        drawn = 0
        use_gl = (
            self._show_primitives
            and self.primitives.count > 0
            and self._detail_visible()
            and self._gl_ready
            and self._program is not None
            and self._vbo is not None
        )
        if use_gl:
            drawn = self._draw_primitives_gl()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if (
            self._show_primitives
            and self.primitives.count > 0
            and self._detail_visible()
            and not use_gl
        ):
            drawn = self._draw_primitives_painter(painter)
        self._paint_plan(painter)
        self._paint_grid(painter)
        self._paint_rooms(painter)
        self._paint_draft(painter)
        self._paint_hud(painter, drawn=drawn, frame_ms=(time.perf_counter() - t0) * 1e3)
        painter.end()

    def _draw_primitives_gl(self) -> int:
        assert self._program is not None and self._vbo is not None
        x0, y0 = self._screen_to_world(QPointF(0, 0))
        x1, y1 = self._screen_to_world(QPointF(self.width(), self.height()))
        indices = self.primitives.query_viewport(x0, y0, x1, y1, ppf=self.ppf)
        if len(indices) == 0:
            return 0

        packed = self.primitives.packed_xy_for_indices(indices)
        self._program.bind()
        self._program.setUniformValue("u_mvp", self._mvp_matrix())
        self._program.setUniformValue("u_color", QColor("#64748b"))

        self._vbo.bind()
        self._vbo.allocate(packed.tobytes(), packed.nbytes)
        self._program.enableAttributeArray(0)
        self._program.setAttributeBuffer(0, 0x1406, 0, 2, 8)  # GL_FLOAT
        gl = self.context().functions()
        gl.glLineWidth(1.0)
        gl.glDrawArrays(0x0001, 0, int(packed.shape[0]))  # GL_LINES
        self._program.disableAttributeArray(0)
        self._vbo.release()
        self._program.release()
        return int(len(indices))

    def _draw_primitives_painter(self, painter: QPainter) -> int:
        """Batched QPainter fallback when the GL program is unavailable."""
        from PySide6.QtCore import QLineF

        x0, y0 = self._screen_to_world(QPointF(0, 0))
        x1, y1 = self._screen_to_world(QPointF(self.width(), self.height()))
        indices = self.primitives.query_viewport(x0, y0, x1, y1, ppf=self.ppf)
        if len(indices) == 0:
            return 0
        pen = QPen(QColor("#64748b"))
        pen.setWidth(1)
        painter.setPen(pen)
        lines = [
            QLineF(
                self._world_to_screen(
                    float(self.primitives.x0[i]), float(self.primitives.y0[i])
                ),
                self._world_to_screen(
                    float(self.primitives.x1[i]), float(self.primitives.y1[i])
                ),
            )
            for i in indices
        ]
        painter.drawLines(lines)
        return int(len(indices))

    def _paint_grid(self, painter: QPainter) -> None:
        grid_pen = QPen(QColor("#334155"))
        grid_pen.setWidth(1)
        painter.setPen(grid_pen)
        x0, y0 = self._screen_to_world(QPointF(0, 0))
        x1, y1 = self._screen_to_world(QPointF(self.width(), self.height()))
        ft0 = int(x0) - 1
        ft1 = int(x1) + 2
        fy0 = int(y0) - 1
        fy1 = int(y1) + 2
        for gx in range(ft0, ft1 + 1):
            p = self._world_to_screen(float(gx), 0.0)
            painter.drawLine(int(p.x()), 0, int(p.x()), self.height())
        for gy in range(fy0, fy1 + 1):
            p = self._world_to_screen(0.0, float(gy))
            painter.drawLine(0, int(p.y()), self.width(), int(p.y()))
        major = QPen(QColor("#475569"))
        major.setWidth(1)
        painter.setPen(major)
        for gx in range(ft0 - (ft0 % 5), ft1 + 1, 5):
            p = self._world_to_screen(float(gx), 0.0)
            painter.drawLine(int(p.x()), 0, int(p.x()), self.height())
        for gy in range(fy0 - (fy0 % 5), fy1 + 1, 5):
            p = self._world_to_screen(0.0, float(gy))
            painter.drawLine(0, int(p.y()), self.width(), int(p.y()))

    def _paint_rooms(self, painter: QPainter) -> None:
        label_font = QFont()
        label_font.setPointSize(10)
        painter.setFont(label_font)
        for index, room in enumerate(self.document.rooms):
            if not self.document.is_layer_visible(room.layer_id):
                continue
            color = _PALETTE[index % len(_PALETTE)]
            rect = self._room_rect_screen(room)
            selected = room.id == self.document.selected_id
            fill = QColor(color)
            fill.setAlpha(90 if selected else 45)
            painter.fillRect(rect, fill)
            outline = QPen(color if selected else QColor("#64748b"))
            outline.setWidth(3 if selected else 1)
            painter.setPen(outline)
            painter.drawRect(rect)
            painter.setPen(QColor("#e2e8f0") if selected else QColor("#94a3b8"))
            painter.drawText(
                rect.adjusted(6, 4, -4, -4),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                room.name,
            )

    def _paint_draft(self, painter: QPainter) -> None:
        if (
            self._draft_a_world is None
            or self._hover_screen is None
            or self._panning
        ):
            return
        a = self._world_to_screen(*self._draft_a_world)
        draft = QRectF(a, self._hover_screen).normalized()
        fill = QColor("#f8fafc")
        fill.setAlpha(40)
        painter.fillRect(draft, fill)
        pen = QPen(QColor("#f8fafc"))
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRect(draft)

    def _paint_hud(self, painter: QPainter, *, drawn: int, frame_ms: float) -> None:
        cache = self.primitives.cache
        self._last_stats = (
            f"primitives: {self.primitives.count:,}  drawn: {drawn:,}  "
            f"frame: {frame_ms:.1f} ms  cache hit/miss: {cache.hits}/{cache.misses}"
        )
        lines = [
            "Wheel zoom · Alt/middle pan · Shift-drag move plan · 2 clicks resize",
            f"Zoom {self._zoom:.2f}×",
        ]
        if self.document.plan is not None and self._plan_image is not None:
            lines.append(
                f"Plan: {self.document.plan.width_ft:.0f}×"
                f"{self.document.plan.height_ft:.0f} ft underlay"
            )
        lines.append(self._last_stats)

        # Opaque backdrop prevents GL/QPainter text trails on macOS.
        line_h = 18
        pad = 8
        box_h = pad * 2 + line_h * len(lines)
        box_w = min(self.width() - 16, 560)
        painter.fillRect(8, 6, box_w, box_h, QColor(30, 41, 59, 220))
        painter.setPen(QColor("#94a3b8"))
        y = 6 + pad + 12
        for line in lines:
            painter.drawText(16, y, line)
            y += line_h
        # Emit only when the HUD string changes (avoids status-bar thrash).
        prev = getattr(self, "_emitted_stats", None)
        if self._last_stats != prev:
            self._emitted_stats = self._last_stats
            self.statsChanged.emit(self._last_stats)

    def _paint_plan(self, painter: QPainter) -> None:
        plan = self.document.plan
        if plan is None or self._plan_image is None:
            return
        if not self.document.is_layer_visible(plan.layer_id):
            return
        top_left = self._world_to_screen(plan.origin_x, plan.origin_y)
        bottom_right = self._world_to_screen(
            plan.origin_x + plan.width_ft, plan.origin_y + plan.height_ft
        )
        target = QRectF(top_left, bottom_right).normalized()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setOpacity(plan.opacity)
        painter.drawImage(target, self._plan_image)
        painter.restore()
        border = QPen(QColor("#94a3b8"))
        border.setWidth(1)
        painter.setPen(border)
        painter.drawRect(target)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.1 if delta > 0 else 1 / 1.1
        old_zoom = self._zoom
        new_zoom = max(0.05, min(8.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-9:
            return
        cursor = event.position()
        wx, wy = self._screen_to_world(cursor)
        self._zoom = new_zoom
        self._pan = QPointF(cursor.x() - wx * self.ppf, cursor.y() - wy * self.ppf)
        self.viewChanged.emit()
        self.update()

    def _plan_contains_screen(self, pos: QPointF) -> bool:
        plan = self.document.plan
        if plan is None or self._plan_image is None:
            return False
        if not self.document.is_layer_visible(plan.layer_id):
            return False
        top_left = self._world_to_screen(plan.origin_x, plan.origin_y)
        bottom_right = self._world_to_screen(
            plan.origin_x + plan.width_ft, plan.origin_y + plan.height_ft
        )
        return QRectF(top_left, bottom_right).normalized().contains(pos)

    def _update_hover_cursor(self, pos: QPointF, modifiers: Qt.KeyboardModifier) -> None:
        if self._dragging_plan:
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        elif self._panning:
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        elif (
            modifiers & Qt.KeyboardModifier.ShiftModifier
            and self._plan_contains_screen(pos)
        ):
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        else:
            self.unsetCursor()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Shift and self._hover_screen is not None:
            self._update_hover_cursor(self._hover_screen, event.modifiers())
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Shift and not self._dragging_plan:
            self.unsetCursor()
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.AltModifier
        ):
            self._panning = True
            self._pan_last = pos
            self._draft_a_world = None
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        # Shift+drag moves the plan underlay (world origin), not the camera.
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            if self.document.plan is not None and self._plan_contains_screen(pos):
                self._dragging_plan = True
                self._plan_drag_last_world = self._screen_to_world(pos)
                self._draft_a_world = None
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return

        if self._draft_a_world is None:
            hit = self._hit_test(pos)
            if hit is not None and hit != self.document.selected_id:
                self.document.select(hit)
                self.selectionChanged.emit()
                self.update()
                return
            if self.document.selected() is None:
                return
            selected = self.document.selected()
            if selected and not self.document.is_layer_visible(selected.layer_id):
                return
            self._draft_a_world = self._screen_to_world(pos)
            self.update()
            return

        room = self.document.selected()
        if room is None:
            self._draft_a_world = None
            self.update()
            return
        x0, y0 = self._draft_a_world
        x1, y1 = self._screen_to_world(pos)
        old_rect = room.rect_tuple()
        new_rect = (x0, y0, x1, y1)
        self._draft_a_world = None
        if old_rect != new_rect:
            self.rectangleCommitted.emit(room.id, old_rect, new_rect)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._hover_screen = pos
        if self._dragging_plan and self._plan_drag_last_world is not None:
            plan = self.document.plan
            if plan is not None:
                wx, wy = self._screen_to_world(pos)
                dx = wx - self._plan_drag_last_world[0]
                dy = wy - self._plan_drag_last_world[1]
                plan.origin_x += dx
                plan.origin_y += dy
                self._plan_drag_last_world = (wx, wy)
                self.documentChanged.emit()
        elif self._panning and self._pan_last is not None:
            delta = pos - self._pan_last
            self._pan += delta
            self._pan_last = pos
            self.viewChanged.emit()
        else:
            self._update_hover_cursor(pos, event.modifiers())
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            was_dragging_plan = self._dragging_plan
            self._panning = False
            self._pan_last = None
            self._dragging_plan = False
            self._plan_drag_last_world = None
            if was_dragging_plan:
                self.documentChanged.emit()
            self._update_hover_cursor(event.position(), event.modifiers())
