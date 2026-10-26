"""Pure room document model (no Qt) for multi-space workbench state."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from workbench.plan import PlanUnderlay


@dataclass
class Layer:
    """Named geometry layer with independent visibility."""

    id: str
    name: str
    visible: bool = True


@dataclass
class Room:
    """One named rectangular space with its own flooring price rule."""

    id: str
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    unit_price: float = 3.50
    waste_fraction: float = 0.10
    layer_id: str = "spaces"

    def polygon_feet(self) -> list[list[float]]:
        xa, xb = sorted((self.x0, self.x1))
        ya, yb = sorted((self.y0, self.y1))
        return [[xa, ya], [xb, ya], [xb, yb], [xa, yb]]

    def set_rectangle_feet(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    def rect_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def is_complete(self) -> bool:
        return self.x0 != self.x1 and self.y0 != self.y1


@dataclass
class RoomDocument:
    """Ordered rooms + layers with a single selection (model-view sync source)."""

    rooms: list[Room] = field(default_factory=list)
    layers: list[Layer] = field(default_factory=list)
    selected_id: str | None = None
    plan: PlanUnderlay | None = None
    _next_index: int = 1

    @classmethod
    def demo(cls) -> RoomDocument:
        """Kitchen 10×12 and Bath 5×8 on the Spaces layer."""
        doc = cls()
        doc.layers = [
            Layer(id="plans", name="Plans", visible=True),
            Layer(id="detail", name="Detail (100k)", visible=True),
            Layer(id="spaces", name="Spaces", visible=True),
            Layer(id="overlays", name="Overlays", visible=True),
        ]
        doc.rooms = [
            Room(
                id="kitchen",
                name="Kitchen",
                x0=0.0,
                y0=0.0,
                x1=10.0,
                y1=12.0,
                unit_price=3.50,
                waste_fraction=0.10,
                layer_id="spaces",
            ),
            Room(
                id="bath",
                name="Bath",
                x0=12.0,
                y0=0.0,
                x1=17.0,
                y1=8.0,
                unit_price=8.00,
                waste_fraction=0.10,
                layer_id="spaces",
            ),
        ]
        doc.selected_id = "kitchen"
        doc._next_index = 3
        return doc

    def layer_by_id(self, layer_id: str) -> Layer | None:
        for layer in self.layers:
            if layer.id == layer_id:
                return layer
        return None

    def is_layer_visible(self, layer_id: str) -> bool:
        layer = self.layer_by_id(layer_id)
        return True if layer is None else layer.visible

    def set_layer_visible(self, layer_id: str, visible: bool) -> bool:
        layer = self.layer_by_id(layer_id)
        if layer is None:
            return False
        layer.visible = visible
        return True

    def visible_rooms(self) -> list[Room]:
        return [r for r in self.rooms if self.is_layer_visible(r.layer_id)]

    def find_room(self, room_id: str) -> Room | None:
        for room in self.rooms:
            if room.id == room_id:
                return room
        return None

    def selected(self) -> Room | None:
        if self.selected_id is None:
            return None
        return self.find_room(self.selected_id)

    def select(self, room_id: str | None) -> None:
        if room_id is None:
            self.selected_id = None
            return
        if self.find_room(room_id) is not None:
            self.selected_id = room_id

    def add_room(self, *, name: str | None = None, layer_id: str = "spaces") -> Room:
        idx = self._next_index
        self._next_index += 1
        room_id = f"room_{idx}"
        label = name or f"Room {idx}"
        offset = 2.0 * (len(self.rooms))
        room = Room(
            id=room_id,
            name=label,
            x0=offset,
            y0=offset,
            x1=offset + 8.0,
            y1=offset + 8.0,
            layer_id=layer_id,
        )
        self.rooms.append(room)
        self.selected_id = room.id
        return room

    def insert_room(self, room: Room, index: int | None = None) -> None:
        if index is None or index >= len(self.rooms):
            self.rooms.append(room)
        else:
            self.rooms.insert(index, room)
        self.selected_id = room.id

    def remove_room(self, room_id: str) -> Room | None:
        room = self.find_room(room_id)
        if room is None:
            return None
        index = self.rooms.index(room)
        self.rooms.pop(index)
        if self.selected_id == room_id:
            self.selected_id = self.rooms[0].id if self.rooms else None
        return room

    def remove_selected(self) -> Room | None:
        room = self.selected()
        if room is None:
            return None
        return self.remove_room(room.id)

    def rename_room(self, room_id: str, name: str) -> str | None:
        room = self.find_room(room_id)
        if room is None:
            return None
        cleaned = name.strip()
        if not cleaned:
            return None
        previous = room.name
        room.name = cleaned
        return previous

    def rename_selected(self, name: str) -> None:
        if self.selected_id is None:
            return
        self.rename_room(self.selected_id, name)

    def complete_rooms(self) -> list[Room]:
        return [r for r in self.rooms if r.is_complete]

    def snapshot_room(self, room_id: str) -> Room | None:
        room = self.find_room(room_id)
        return deepcopy(room) if room is not None else None

    def set_plan(self, plan: PlanUnderlay | None) -> None:
        self.plan = plan

