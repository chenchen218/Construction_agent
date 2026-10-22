"""Thin workbench window: define room → call engine → show area & cost."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from engine import EstimateRequest, estimate_flooring
from engine.api import EstimateFailure, EstimateResult
from workbench.canvas import RoomCanvas


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Construction Estimating Workbench")
        self.resize(720, 560)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("Room flooring estimate")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        hint = QLabel(
            "Define a rectangular room on the canvas (or keep the default 10×12 ft), "
            "set the material unit price, then estimate."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b;")
        layout.addWidget(hint)

        self.canvas = RoomCanvas()
        layout.addWidget(self.canvas, stretch=1)

        form_row = QHBoxLayout()
        form = QFormLayout()
        self.price_spin = QDoubleSpinBox()
        self.price_spin.setRange(0.0, 1_000_000.0)
        self.price_spin.setDecimals(2)
        self.price_spin.setSingleStep(0.25)
        self.price_spin.setValue(3.50)
        self.price_spin.setPrefix("$ ")
        self.price_spin.setSuffix(" / sq ft")
        form.addRow("Unit price (USD/sqft)", self.price_spin)

        self.poly_label = QLabel()
        self.poly_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("Polygon (ft)", self.poly_label)
        form_row.addLayout(form, stretch=1)

        self.estimate_btn = QPushButton("Estimate flooring")
        self.estimate_btn.setDefault(True)
        self.estimate_btn.clicked.connect(self._on_estimate)
        form_row.addWidget(self.estimate_btn, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(form_row)

        self.result_label = QLabel("Area: —    Cost: —")
        result_font = QFont()
        result_font.setPointSize(14)
        self.result_label.setFont(result_font)
        layout.addWidget(self.result_label)

        self.canvas.polygonChanged.connect(self._on_polygon_changed)
        self._on_polygon_changed(self.canvas.polygon_feet())

    def _on_polygon_changed(self, polygon: list) -> None:
        if not polygon:
            self.poly_label.setText("(incomplete)")
            return
        pts = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in polygon)
        self.poly_label.setText(pts)

    def _on_estimate(self) -> None:
        polygon = self.canvas.polygon_feet()
        request = EstimateRequest(
            polygon=polygon,
            unit_price=float(self.price_spin.value()),
            length_unit="ft",
            price_unit="USD/sqft",
        )
        result = estimate_flooring(request)

        if isinstance(result, EstimateFailure):
            messages = "\n".join(f"• {i.message}" for i in result.issues)
            self.result_label.setText("Area: —    Cost: —")
            QMessageBox.warning(self, "Validation errors", messages)
            return

        assert isinstance(result, EstimateResult)
        self.result_label.setText(
            f"Area: {result.area:.2f} {result.area_unit}    "
            f"Cost: ${result.cost:,.2f} {result.currency}"
        )
