"""Undo commands and layer visibility for the workbench document."""

from __future__ import annotations

import pytest
from PySide6.QtGui import QUndoStack
from PySide6.QtWidgets import QApplication

from workbench.commands import (
    AddRoomCommand,
    RemoveRoomCommand,
    RenameRoomCommand,
    SetLayerVisibilityCommand,
    SetRectangleCommand,
)
from workbench.rooms import RoomDocument


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_demo_has_layers():
    doc = RoomDocument.demo()
    assert [layer.id for layer in doc.layers] == [
        "plans",
        "detail",
        "spaces",
        "overlays",
    ]
    assert all(r.layer_id == "spaces" for r in doc.rooms)


def test_layer_visibility_hides_rooms():
    doc = RoomDocument.demo()
    assert len(doc.visible_rooms()) == 2
    doc.set_layer_visible("spaces", False)
    assert doc.visible_rooms() == []
    doc.set_layer_visible("spaces", True)
    assert len(doc.visible_rooms()) == 2


def test_undo_add_and_remove_room(qapp):
    doc = RoomDocument.demo()
    stack = QUndoStack()
    room = doc.add_room(name="Office")
    doc.remove_room(room.id)
    stack.push(AddRoomCommand(doc, room))
    assert doc.find_room(room.id) is not None
    assert len(doc.rooms) == 3
    stack.undo()
    assert doc.find_room(room.id) is None
    assert len(doc.rooms) == 2
    stack.redo()
    assert doc.find_room(room.id) is not None


def test_undo_rename_and_rectangle(qapp):
    doc = RoomDocument.demo()
    stack = QUndoStack()
    kitchen = doc.find_room("kitchen")
    assert kitchen is not None
    stack.push(RenameRoomCommand(doc, "kitchen", "Kitchen", "Galley"))
    assert kitchen.name == "Galley"
    stack.undo()
    assert kitchen.name == "Kitchen"

    old = kitchen.rect_tuple()
    new = (1.0, 1.0, 9.0, 11.0)
    stack.push(SetRectangleCommand(doc, "kitchen", old, new))
    assert kitchen.rect_tuple() == new
    stack.undo()
    assert kitchen.rect_tuple() == old


def test_undo_layer_visibility(qapp):
    doc = RoomDocument.demo()
    stack = QUndoStack()
    stack.push(SetLayerVisibilityCommand(doc, "spaces", True, False))
    assert doc.is_layer_visible("spaces") is False
    stack.undo()
    assert doc.is_layer_visible("spaces") is True


def test_undo_delete_restores_index(qapp):
    doc = RoomDocument.demo()
    stack = QUndoStack()
    bath = doc.find_room("bath")
    assert bath is not None
    index = doc.rooms.index(bath)
    stack.push(RemoveRoomCommand(doc, bath, index))
    assert doc.find_room("bath") is None
    stack.undo()
    assert doc.find_room("bath") is not None
    assert doc.rooms[index].id == "bath"
