"""SQLite-backed material catalog for reusable pricing rules."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from engine.models import MaterialRule


_SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    unit_price REAL NOT NULL,
    price_unit TEXT NOT NULL,
    quantity_kind TEXT NOT NULL,
    waste_fraction REAL NOT NULL DEFAULT 0,
    thickness REAL,
    thickness_unit TEXT NOT NULL DEFAULT 'ft'
);
"""


class MaterialCatalog:
    """Persist and load ``MaterialRule`` rows from a SQLite file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def upsert(self, rule: MaterialRule) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO materials (
                    id, name, unit_price, price_unit, quantity_kind,
                    waste_fraction, thickness, thickness_unit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    unit_price=excluded.unit_price,
                    price_unit=excluded.price_unit,
                    quantity_kind=excluded.quantity_kind,
                    waste_fraction=excluded.waste_fraction,
                    thickness=excluded.thickness,
                    thickness_unit=excluded.thickness_unit
                """,
                (
                    rule.id,
                    rule.name,
                    rule.unit_price,
                    rule.price_unit,
                    rule.quantity_kind,
                    rule.waste_fraction,
                    rule.thickness,
                    rule.thickness_unit,
                ),
            )

    def get(self, material_id: str) -> MaterialRule | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM materials WHERE id = ?", (material_id,)
            ).fetchone()
        if row is None:
            return None
        return MaterialRule(
            id=row["id"],
            name=row["name"],
            unit_price=float(row["unit_price"]),
            price_unit=row["price_unit"],
            quantity_kind=row["quantity_kind"],
            waste_fraction=float(row["waste_fraction"]),
            thickness=row["thickness"],
            thickness_unit=row["thickness_unit"],
        )

    def list_all(self) -> list[MaterialRule]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM materials ORDER BY id").fetchall()
        return [
            MaterialRule(
                id=row["id"],
                name=row["name"],
                unit_price=float(row["unit_price"]),
                price_unit=row["price_unit"],
                quantity_kind=row["quantity_kind"],
                waste_fraction=float(row["waste_fraction"]),
                thickness=row["thickness"],
                thickness_unit=row["thickness_unit"],
            )
            for row in rows
        ]
