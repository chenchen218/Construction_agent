"""Multi-room workbench: layers, undo/redo, zoomable canvas, estimates."""

from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from engine import (
    Assembly,
    EstimateFailure,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)
from workbench.canvas import RoomCanvas
from workbench.commands import (
    AddRoomCommand,
    RemoveRoomCommand,
    RenameRoomCommand,
    SetLayerVisibilityCommand,
    SetPriceCommand,
    SetRectangleCommand,
    SetWasteCommand,
)
from workbench.import_job import ImportResult, start_plan_import
from workbench.plan import PlanUnderlay
from workbench.primitives import PrimitiveStore
from workbench.rooms import RoomDocument
from workbench.versions import EstimateVersionStore


class MainWindow(QMainWindow):
    PROJECT_ID = "default"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Construction Estimating Workbench")
        self.resize(960, 720)

        self.undo_stack = QUndoStack(self)
        self.canvas = RoomCanvas(document=RoomDocument.demo())
        self._import_thread = None
        self._import_worker = None
        self._import_cancel = None
        self._version_store = EstimateVersionStore()
        self._last_result: ProjectEstimateResult | None = None

        self._build_toolbar()
        self._build_ui()
        self._syncing_form = False
        self._price_baseline: float | None = None
        self._waste_baseline: float | None = None

        self.canvas.documentChanged.connect(self._on_document_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)
        self.canvas.rectangleCommitted.connect(self._on_rectangle_committed)
        self.canvas.statsChanged.connect(self._on_canvas_stats)
        self.undo_stack.indexChanged.connect(self._on_undo_index_changed)

        self._refresh_room_list()
        self._refresh_layers()
        self._load_selected_into_form()
        self._set_import_idle()
        self._refresh_version_list()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Edit")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        undo_action = self.undo_stack.createUndoAction(self, "Undo")
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        redo_action = self.undo_stack.createRedoAction(self, "Redo")
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        toolbar.addAction(undo_action)
        toolbar.addAction(redo_action)
        toolbar.addSeparator()

        import_plan = QAction("Import plan…", self)
        import_plan.setShortcut(QKeySequence("Ctrl+I"))
        import_plan.triggered.connect(self._on_import_plan)
        toolbar.addAction(import_plan)

        clear_plan = QAction("Clear plan", self)
        clear_plan.triggered.connect(self._on_clear_plan)
        toolbar.addAction(clear_plan)
        toolbar.addSeparator()

        load_stress = QAction("Load 100k primitives", self)
        load_stress.triggered.connect(self._on_load_stress_primitives)
        toolbar.addAction(load_stress)
        clear_prims = QAction("Clear primitives", self)
        clear_prims.triggered.connect(self._on_clear_primitives)
        toolbar.addAction(clear_prims)
        toolbar.addSeparator()

        fit_plan = QAction("Fit plan", self)
        fit_plan.triggered.connect(self.canvas.fit_plan)
        toolbar.addAction(fit_plan)
        reset_view = QAction("Reset view", self)
        reset_view.triggered.connect(self.canvas.zoom_reset)
        toolbar.addAction(reset_view)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("Multi-room flooring estimate")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        hint = QLabel(
            "Import a plan underlay, then Shift-drag to move it. "
            "Alt/middle-drag pans the view; wheel zooms. "
            "Toggle layers and undo room edits (⌘Z / ⌘⇧Z)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b;")
        layout.addWidget(hint)

        import_row = QHBoxLayout()
        self.import_status = QLabel("No plan loaded")
        self.import_status.setStyleSheet("color: #64748b;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(180)
        self.cancel_import_btn = QPushButton("Cancel import")
        self.cancel_import_btn.clicked.connect(self._on_cancel_import)
        import_row.addWidget(self.import_status, stretch=1)
        import_row.addWidget(self.progress)
        import_row.addWidget(self.cancel_import_btn)
        layout.addLayout(import_row)

        body = QHBoxLayout()
        layout.addLayout(body, stretch=1)

        side = QVBoxLayout()
        side_label = QLabel("Rooms")
        side_label.setStyleSheet("font-weight: 600;")
        side.addWidget(side_label)

        self.room_list = QListWidget()
        self.room_list.currentItemChanged.connect(self._on_list_selection)
        side.addWidget(self.room_list, stretch=1)

        btn_row = QHBoxLayout()
        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self._on_add_room)
        self.rename_btn = QPushButton("Rename")
        self.rename_btn.clicked.connect(self._on_rename_room)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._on_delete_room)
        btn_row.addWidget(self.add_btn)
        btn_row.addWidget(self.rename_btn)
        btn_row.addWidget(self.delete_btn)
        side.addLayout(btn_row)

        layers_label = QLabel("Layers")
        layers_label.setStyleSheet("font-weight: 600;")
        side.addWidget(layers_label)
        self.layer_box = QVBoxLayout()
        side.addLayout(self.layer_box)
        self._layer_checks: dict[str, QCheckBox] = {}

        form = QFormLayout()
        self.price_spin = QDoubleSpinBox()
        self.price_spin.setRange(0.0, 1_000_000.0)
        self.price_spin.setDecimals(2)
        self.price_spin.setSingleStep(0.25)
        self.price_spin.setPrefix("$ ")
        self.price_spin.setSuffix(" / sq ft")
        self.price_spin.valueChanged.connect(self._on_price_changed)
        self.price_spin.editingFinished.connect(self._commit_price)
        form.addRow("Unit price", self.price_spin)

        self.waste_spin = QDoubleSpinBox()
        self.waste_spin.setRange(0.0, 100.0)
        self.waste_spin.setDecimals(1)
        self.waste_spin.setSingleStep(1.0)
        self.waste_spin.setSuffix(" %")
        self.waste_spin.valueChanged.connect(self._on_waste_changed)
        self.waste_spin.editingFinished.connect(self._commit_waste)
        form.addRow("Waste", self.waste_spin)
        side.addLayout(form)

        poly_caption = QLabel("Polygon (ft)")
        poly_caption.setStyleSheet("color: #64748b;")
        side.addWidget(poly_caption)
        self.poly_label = QLabel()
        self.poly_label.setWordWrap(True)
        self.poly_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.poly_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.poly_label.setMinimumHeight(64)
        self.poly_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding
        )
        self.poly_label.setStyleSheet(
            "QLabel { background: #f8fafc; border: 1px solid #e2e8f0; "
            "border-radius: 4px; padding: 6px; }"
        )
        side.addWidget(self.poly_label)

        side_wrap = QWidget()
        side_wrap.setLayout(side)
        side_wrap.setFixedWidth(260)
        body.addWidget(side_wrap)
        body.addWidget(self.canvas, stretch=1)

        estimate_row = QHBoxLayout()
        self.estimate_btn = QPushButton("Estimate all rooms")
        self.estimate_btn.setDefault(True)
        self.estimate_btn.clicked.connect(self._on_estimate)
        self.save_version_btn = QPushButton("Save version")
        self.save_version_btn.setEnabled(False)
        self.save_version_btn.clicked.connect(self._on_save_version)
        estimate_row.addStretch(1)
        estimate_row.addWidget(self.estimate_btn)
        estimate_row.addWidget(self.save_version_btn)
        layout.addLayout(estimate_row)

        self.result_label = QLabel("Total area: —    Total cost: —")
        result_font = QFont()
        result_font.setPointSize(14)
        self.result_label.setFont(result_font)
        layout.addWidget(self.result_label)

        bottom = QHBoxLayout()
        layout.addLayout(bottom)

        left_col = QVBoxLayout()
        breakdown_label = QLabel("Cost breakdown")
        breakdown_label.setStyleSheet("font-weight: 600;")
        left_col.addWidget(breakdown_label)
        self.breakdown = QTextEdit()
        self.breakdown.setReadOnly(True)
        self.breakdown.setMaximumHeight(150)
        self.breakdown.setPlaceholderText("Line items appear here after estimate.")
        left_col.addWidget(self.breakdown)
        bottom.addLayout(left_col, stretch=3)

        right_col = QVBoxLayout()
        backend = (
            "PostgreSQL" if self._version_store.backend == "postgres" else "SQLite"
        )
        versions_label = QLabel(f"Saved versions ({backend})")
        versions_label.setStyleSheet("font-weight: 600;")
        right_col.addWidget(versions_label)
        self.version_list = QListWidget()
        self.version_list.setMaximumHeight(150)
        self.version_list.setSelectionMode(
            QListWidget.SelectionMode.ExtendedSelection
        )
        right_col.addWidget(self.version_list)
        ver_btns = QHBoxLayout()
        self.diff_btn = QPushButton("Diff")
        self.diff_btn.setToolTip(
            "Diff two selected versions, or the latest vs previous if one/none selected."
        )
        self.diff_btn.clicked.connect(self._on_diff_versions)
        self.delete_version_btn = QPushButton("Delete")
        self.delete_version_btn.clicked.connect(self._on_delete_version)
        ver_btns.addWidget(self.diff_btn)
        ver_btns.addWidget(self.delete_version_btn)
        right_col.addLayout(ver_btns)
        bottom.addLayout(right_col, stretch=2)

    def _doc(self) -> RoomDocument:
        return self.canvas.document

    def _refresh_after_command(self) -> None:
        self._refresh_room_list()
        self._refresh_layers()
        self._load_selected_into_form()
        self.canvas.update()

    def _on_undo_index_changed(self, _index: int) -> None:
        self._refresh_after_command()

    def _refresh_layers(self) -> None:
        # Rebuild checkboxes if layer set changed.
        existing = set(self._layer_checks)
        wanted = {layer.id for layer in self._doc().layers}
        if existing != wanted:
            while self.layer_box.count():
                item = self.layer_box.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            self._layer_checks.clear()
            for layer in self._doc().layers:
                check = QCheckBox(layer.name)
                check.setChecked(layer.visible)
                check.toggled.connect(
                    lambda checked, lid=layer.id: self._on_layer_toggled(lid, checked)
                )
                self.layer_box.addWidget(check)
                self._layer_checks[layer.id] = check
        else:
            for layer in self._doc().layers:
                check = self._layer_checks[layer.id]
                check.blockSignals(True)
                check.setChecked(layer.visible)
                check.blockSignals(False)

    def _on_layer_toggled(self, layer_id: str, checked: bool) -> None:
        layer = self._doc().layer_by_id(layer_id)
        if layer is None or layer.visible == checked:
            return
        self.undo_stack.push(
            SetLayerVisibilityCommand(self._doc(), layer_id, layer.visible, checked)
        )

    def _refresh_room_list(self) -> None:
        self.room_list.blockSignals(True)
        self.room_list.clear()
        selected_row = -1
        for i, room in enumerate(self._doc().rooms):
            hidden = "" if self._doc().is_layer_visible(room.layer_id) else " (hidden)"
            item = QListWidgetItem(
                f"{room.name}  (${room.unit_price:.2f}/sqft){hidden}"
            )
            item.setData(Qt.ItemDataRole.UserRole, room.id)
            self.room_list.addItem(item)
            if room.id == self._doc().selected_id:
                selected_row = i
        if selected_row >= 0:
            self.room_list.setCurrentRow(selected_row)
        self.room_list.blockSignals(False)
        self.delete_btn.setEnabled(bool(self._doc().rooms))
        self.rename_btn.setEnabled(bool(self._doc().rooms))

    def _load_selected_into_form(self) -> None:
        room = self._doc().selected()
        self._syncing_form = True
        if room is None:
            self.price_spin.setEnabled(False)
            self.waste_spin.setEnabled(False)
            self.poly_label.setText("(no room selected)")
            self._price_baseline = None
            self._waste_baseline = None
        else:
            self.price_spin.setEnabled(True)
            self.waste_spin.setEnabled(True)
            self.price_spin.setValue(room.unit_price)
            self.waste_spin.setValue(room.waste_fraction * 100.0)
            self._price_baseline = room.unit_price
            self._waste_baseline = room.waste_fraction
            pts = "\n".join(f"({x:.1f}, {y:.1f})" for x, y in room.polygon_feet())
            self.poly_label.setText(pts)
        self._syncing_form = False

    def _on_list_selection(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        room_id = current.data(Qt.ItemDataRole.UserRole)
        if room_id != self._doc().selected_id:
            self.canvas.select_room(room_id)

    def _on_canvas_selection(self) -> None:
        self._refresh_room_list()
        self._load_selected_into_form()

    def _on_document_changed(self) -> None:
        self._refresh_room_list()
        self._load_selected_into_form()

    def _on_rectangle_committed(
        self,
        room_id: str,
        old_rect: tuple,
        new_rect: tuple,
    ) -> None:
        self.undo_stack.push(
            SetRectangleCommand(self._doc(), room_id, old_rect, new_rect)
        )

    def _on_price_changed(self, value: float) -> None:
        if self._syncing_form:
            return
        room = self._doc().selected()
        if room is None:
            return
        # Live preview while dragging; commit on editingFinished.
        room.unit_price = float(value)
        self._refresh_room_list()

    def _commit_price(self) -> None:
        room = self._doc().selected()
        if room is None or self._price_baseline is None:
            return
        new_price = float(self.price_spin.value())
        if abs(new_price - self._price_baseline) < 1e-9:
            return
        # Revert live preview, then push undoable command.
        old = self._price_baseline
        room.unit_price = old
        self.undo_stack.push(SetPriceCommand(self._doc(), room.id, old, new_price))
        self._price_baseline = new_price

    def _on_waste_changed(self, value: float) -> None:
        if self._syncing_form:
            return
        room = self._doc().selected()
        if room is None:
            return
        room.waste_fraction = float(value) / 100.0

    def _commit_waste(self) -> None:
        room = self._doc().selected()
        if room is None or self._waste_baseline is None:
            return
        new_waste = float(self.waste_spin.value()) / 100.0
        if abs(new_waste - self._waste_baseline) < 1e-12:
            return
        old = self._waste_baseline
        room.waste_fraction = old
        self.undo_stack.push(SetWasteCommand(self._doc(), room.id, old, new_waste))
        self._waste_baseline = new_waste

    def _on_add_room(self) -> None:
        # Create via document helper, then wrap as undo (remove then re-insert).
        room = self._doc().add_room()
        # Undo stack redo expects room absent first — remove then push.
        self._doc().remove_room(room.id)
        self.undo_stack.push(AddRoomCommand(self._doc(), room))

    def _on_rename_room(self) -> None:
        room = self._doc().selected()
        if room is None:
            return
        name, ok = QInputDialog.getText(self, "Rename room", "Name:", text=room.name)
        if not ok:
            return
        cleaned = name.strip()
        if not cleaned or cleaned == room.name:
            return
        self.undo_stack.push(
            RenameRoomCommand(self._doc(), room.id, room.name, cleaned)
        )

    def _on_delete_room(self) -> None:
        if not self._doc().rooms:
            return
        if len(self._doc().rooms) == 1:
            QMessageBox.information(
                self, "Keep one room", "At least one room is required."
            )
            return
        room = self._doc().selected()
        if room is None:
            return
        index = self._doc().rooms.index(room)
        self.undo_stack.push(RemoveRoomCommand(self._doc(), deepcopy(room), index))

    def _set_import_idle(self) -> None:
        self.progress.setValue(0)
        self.cancel_import_btn.setEnabled(False)
        if self._doc().plan is None:
            self.import_status.setText("No plan loaded")
        else:
            plan = self._doc().plan
            self.import_status.setText(
                f"Plan: {plan.source_path} "
                f"({plan.width_ft:.0f}×{plan.height_ft:.0f} ft)"
            )

    def _on_import_plan(self) -> None:
        if self._import_thread is not None and self._import_thread.isRunning():
            QMessageBox.information(
                self, "Import in progress", "Wait for the current import to finish."
            )
            return
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Import plan",
            "",
            "Plans (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff *.pdf);;"
            "All files (*)",
        )
        if not path:
            return
        width_ft, ok = QInputDialog.getDouble(
            self,
            "Plan scale",
            "Plan sheet width (feet):",
            40.0,
            1.0,
            10_000.0,
            1,
        )
        if not ok:
            return

        thread, worker, token = start_plan_import(path, width_ft=width_ft)
        self._import_thread = thread
        self._import_worker = worker
        self._import_cancel = token
        self.progress.setValue(0)
        self.cancel_import_btn.setEnabled(True)
        self.import_status.setText("Importing…")

        worker.progress.connect(self._on_import_progress)
        worker.finished.connect(self._on_import_finished)
        worker.failed.connect(self._on_import_failed)
        worker.cancelled.connect(self._on_import_cancelled)
        thread.finished.connect(self._on_import_thread_finished)
        thread.start()

    def _on_cancel_import(self) -> None:
        if self._import_cancel is not None:
            self._import_cancel.cancel()
            self.import_status.setText("Cancelling…")

    def _on_import_progress(self, percent: int, status: str) -> None:
        self.progress.setValue(percent)
        self.import_status.setText(status)

    def _on_import_finished(self, result: object) -> None:
        assert isinstance(result, ImportResult)
        plan = PlanUnderlay(
            source_path=result.path,
            width_ft=result.width_ft,
            height_ft=result.height_ft,
            origin_x=0.0,
            origin_y=0.0,
            opacity=0.70,
            layer_id="plans",
        )
        self._doc().set_plan(plan)
        self.canvas.set_plan_image(result.image)
        # Frame the whole sheet — default zoom sits on the small demo rooms
        # and makes a large plan look like a blown-up pixel patch.
        self.canvas.fit_plan()
        self._set_import_idle()
        self._refresh_layers()
        QMessageBox.information(
            self,
            "Plan imported",
            "The demo Kitchen/Bath boxes are still in the top-left corner — "
            "they are not auto-traced from the drawing.\n\n"
            "• Shift-drag the plan to reposition the underlay\n"
            "• Select a room, then click two corners to resize it onto a room",
        )

    def _on_import_failed(self, message: str) -> None:
        self._set_import_idle()
        QMessageBox.warning(self, "Import failed", message)

    def _on_import_cancelled(self) -> None:
        self.import_status.setText("Import cancelled")
        self.progress.setValue(0)
        self.cancel_import_btn.setEnabled(False)

    def _on_import_thread_finished(self) -> None:
        self._import_thread = None
        self._import_worker = None
        self._import_cancel = None
        self.cancel_import_btn.setEnabled(False)

    def _on_clear_plan(self) -> None:
        self.canvas.clear_plan()
        self._set_import_idle()

    def _on_load_stress_primitives(self) -> None:
        self.import_status.setText("Generating 100,000 primitives…")
        store = PrimitiveStore.generate_stress(100_000)
        self.canvas.set_primitives(store, show=True)
        # Ensure the Detail layer exists and is visible.
        if self._doc().layer_by_id("detail") is None:
            from workbench.rooms import Layer

            self._doc().layers.insert(
                1, Layer(id="detail", name="Detail (100k)", visible=True)
            )
            self._refresh_layers()
        else:
            self._doc().set_layer_visible("detail", True)
            self._refresh_layers()
        self.import_status.setText(
            f"Loaded {store.count:,} primitives "
            f"(spatial cells≈{len(store.index.cells) if store.index else 0})"
        )

    def _on_clear_primitives(self) -> None:
        self.canvas.clear_primitives()
        self.import_status.setText("Cleared detail primitives")

    def _on_canvas_stats(self, text: str) -> None:
        # Keep status line fresh while panning a large soup.
        if self.canvas.primitives.count > 0:
            self.import_status.setText(text)

    def _build_estimate_request(self) -> ProjectEstimateRequest | None:
        rooms = self._doc().complete_rooms()
        if not rooms:
            return None
        spaces: list[Space] = []
        materials: list[MaterialRule] = []
        for room in rooms:
            mat_id = f"mat_{room.id}"
            spaces.append(
                Space(
                    id=room.id,
                    name=room.name,
                    polygon=room.polygon_feet(),
                    material_id=mat_id,
                    length_unit="ft",
                    assembly_id="project",
                )
            )
            materials.append(
                MaterialRule(
                    id=mat_id,
                    name=f"{room.name} flooring",
                    unit_price=room.unit_price,
                    price_unit="USD/sqft",
                    quantity_kind="area",
                    waste_fraction=room.waste_fraction,
                )
            )
        return ProjectEstimateRequest(
            spaces=spaces,
            materials=materials,
            assemblies=[Assembly(id="project", name="Project floors")],
        )

    def _on_estimate(self) -> None:
        request = self._build_estimate_request()
        if request is None:
            QMessageBox.warning(
                self, "No rooms", "Add at least one room with a non-zero area."
            )
            return

        result = estimate_project(request)

        if isinstance(result, EstimateFailure):
            messages = "\n".join(f"• {i.message}" for i in result.issues)
            self.result_label.setText("Total area: —    Total cost: —")
            self.breakdown.clear()
            self._last_result = None
            self.save_version_btn.setEnabled(False)
            QMessageBox.warning(self, "Validation errors", messages)
            return

        assert isinstance(result, ProjectEstimateResult)
        self._last_result = result
        self.save_version_btn.setEnabled(True)
        self.result_label.setText(
            f"Total area: {result.total_area:.2f} {result.area_unit}    "
            f"Total cost: ${result.total_cost:,.2f} {result.currency}"
        )
        lines: list[str] = []
        for item in result.line_items:
            lines.append(
                f"{item.space_name} · {item.material_name}: "
                f"{item.raw_quantity:.2f} {item.quantity_unit} raw, "
                f"{item.extended_quantity:.2f} w/ {item.waste_fraction:.0%} waste → "
                f"${item.cost:,.2f}"
            )
        if result.assemblies:
            asm = result.assemblies[0]
            lines.append(
                f"— {asm.assembly_name}: {asm.line_item_count} rooms, "
                f"{asm.total_area:.2f} {asm.area_unit}, "
                f"${asm.total_cost:,.2f}"
            )
        self.breakdown.setPlainText("\n".join(lines))

    def _refresh_version_list(self) -> None:
        self.version_list.clear()
        for summary in self._version_store.list_versions(self.PROJECT_ID):
            item = QListWidgetItem(
                f"#{summary.id}  {summary.label}  "
                f"${summary.total_cost:,.2f}  ({summary.created_at})"
            )
            item.setData(Qt.ItemDataRole.UserRole, summary.id)
            self.version_list.addItem(item)

    def _on_save_version(self) -> None:
        if self._last_result is None:
            QMessageBox.information(
                self, "Nothing to save", "Run an estimate before saving a version."
            )
            return
        label, ok = QInputDialog.getText(
            self,
            "Save estimate version",
            "Label:",
            text=f"v{len(self._version_store.list_versions(self.PROJECT_ID)) + 1}",
        )
        if not ok:
            return
        summary = self._version_store.save(
            self._last_result,
            project_id=self.PROJECT_ID,
            label=label.strip() or None,
        )
        self._refresh_version_list()
        self.import_status.setText(
            f"Saved version #{summary.id} “{summary.label}” "
            f"(${summary.total_cost:,.2f})"
        )

    def _selected_version_ids(self) -> list[int]:
        ids: list[int] = []
        for item in self.version_list.selectedItems():
            vid = item.data(Qt.ItemDataRole.UserRole)
            if vid is not None:
                ids.append(int(vid))
        return ids

    def _on_diff_versions(self) -> None:
        versions = self._version_store.list_versions(self.PROJECT_ID)
        if len(versions) < 2:
            QMessageBox.information(
                self, "Need two versions", "Save at least two estimate versions to diff."
            )
            return
        selected = self._selected_version_ids()
        if len(selected) >= 2:
            old_id, new_id = sorted(selected[:2])
        else:
            # Newest is first in list_versions (DESC).
            new_id, old_id = versions[0].id, versions[1].id
        try:
            diff = self._version_store.diff(old_id, new_id)
        except KeyError as exc:
            QMessageBox.warning(self, "Diff failed", str(exc))
            return
        text = EstimateVersionStore.format_diff(diff)
        self.breakdown.setPlainText(text)
        self.result_label.setText(
            f"Diff Δ cost: ${diff.delta_total_cost:+,.2f}    "
            f"Δ area: {diff.delta_total_area:+.2f}"
        )

    def _on_delete_version(self) -> None:
        selected = self._selected_version_ids()
        if not selected:
            QMessageBox.information(
                self, "Select a version", "Select one or more versions to delete."
            )
            return
        confirm = QMessageBox.question(
            self,
            "Delete versions",
            f"Delete {len(selected)} saved version(s)?",
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        for vid in selected:
            self._version_store.delete(vid)
        self._refresh_version_list()
