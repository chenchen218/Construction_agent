"""QUndoStack commands for room document edits (model-view sync)."""

from __future__ import annotations

from copy import deepcopy

from PySide6.QtGui import QUndoCommand

from workbench.rooms import Room, RoomDocument


class AddRoomCommand(QUndoCommand):
    def __init__(self, document: RoomDocument, room: Room, parent=None):
        super().__init__(f"Add {room.name}", parent)
        self._doc = document
        self._room = deepcopy(room)
        self._prev_selected = document.selected_id

    def redo(self) -> None:
        if self._doc.find_room(self._room.id) is None:
            self._doc.insert_room(deepcopy(self._room))
        self._doc.select(self._room.id)

    def undo(self) -> None:
        self._doc.remove_room(self._room.id)
        self._doc.select(self._prev_selected)


class RemoveRoomCommand(QUndoCommand):
    def __init__(self, document: RoomDocument, room: Room, index: int, parent=None):
        super().__init__(f"Delete {room.name}", parent)
        self._doc = document
        self._room = deepcopy(room)
        self._index = index
        self._prev_selected = document.selected_id

    def redo(self) -> None:
        self._doc.remove_room(self._room.id)

    def undo(self) -> None:
        self._doc.insert_room(deepcopy(self._room), self._index)
        self._doc.select(self._prev_selected)


class RenameRoomCommand(QUndoCommand):
    def __init__(
        self, document: RoomDocument, room_id: str, old_name: str, new_name: str, parent=None
    ):
        super().__init__(f"Rename to {new_name}", parent)
        self._doc = document
        self._room_id = room_id
        self._old = old_name
        self._new = new_name

    def redo(self) -> None:
        self._doc.rename_room(self._room_id, self._new)

    def undo(self) -> None:
        self._doc.rename_room(self._room_id, self._old)


class SetRectangleCommand(QUndoCommand):
    def __init__(
        self,
        document: RoomDocument,
        room_id: str,
        old_rect: tuple[float, float, float, float],
        new_rect: tuple[float, float, float, float],
        parent=None,
    ):
        super().__init__("Resize room", parent)
        self._doc = document
        self._room_id = room_id
        self._old = old_rect
        self._new = new_rect

    def redo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.set_rectangle_feet(*self._new)

    def undo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.set_rectangle_feet(*self._old)


class SetPriceCommand(QUndoCommand):
    def __init__(
        self,
        document: RoomDocument,
        room_id: str,
        old_price: float,
        new_price: float,
        parent=None,
    ):
        super().__init__("Set unit price", parent)
        self._doc = document
        self._room_id = room_id
        self._old = old_price
        self._new = new_price

    def redo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.unit_price = self._new

    def undo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.unit_price = self._old


class SetWasteCommand(QUndoCommand):
    def __init__(
        self,
        document: RoomDocument,
        room_id: str,
        old_waste: float,
        new_waste: float,
        parent=None,
    ):
        super().__init__("Set waste", parent)
        self._doc = document
        self._room_id = room_id
        self._old = old_waste
        self._new = new_waste

    def redo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.waste_fraction = self._new

    def undo(self) -> None:
        room = self._doc.find_room(self._room_id)
        if room is not None:
            room.waste_fraction = self._old


class SetLayerVisibilityCommand(QUndoCommand):
    def __init__(
        self,
        document: RoomDocument,
        layer_id: str,
        old_visible: bool,
        new_visible: bool,
        parent=None,
    ):
        super().__init__("Toggle layer", parent)
        self._doc = document
        self._layer_id = layer_id
        self._old = old_visible
        self._new = new_visible

    def redo(self) -> None:
        self._doc.set_layer_visible(self._layer_id, self._new)

    def undo(self) -> None:
        self._doc.set_layer_visible(self._layer_id, self._old)
