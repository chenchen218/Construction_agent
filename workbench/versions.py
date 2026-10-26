"""SQLite-backed versioned cost estimates with line-item diffs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import sqlite3

from engine.models import CostLineItem, ProjectEstimateResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS estimate_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    label TEXT NOT NULL,
    created_at TEXT NOT NULL,
    total_cost REAL NOT NULL,
    total_area REAL NOT NULL,
    total_volume REAL NOT NULL,
    area_unit TEXT NOT NULL,
    volume_unit TEXT NOT NULL,
    currency TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS estimate_line_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL REFERENCES estimate_versions(id) ON DELETE CASCADE,
    space_id TEXT NOT NULL,
    space_name TEXT NOT NULL,
    material_id TEXT NOT NULL,
    material_name TEXT NOT NULL,
    quantity_kind TEXT NOT NULL,
    raw_quantity REAL NOT NULL,
    waste_fraction REAL NOT NULL,
    extended_quantity REAL NOT NULL,
    quantity_unit TEXT NOT NULL,
    unit_price REAL NOT NULL,
    price_unit TEXT NOT NULL,
    cost REAL NOT NULL,
    plan_area REAL NOT NULL,
    area_unit TEXT NOT NULL,
    assembly_id TEXT,
    assembly_name TEXT
);

CREATE INDEX IF NOT EXISTS idx_versions_project
    ON estimate_versions(project_id, id);
CREATE INDEX IF NOT EXISTS idx_lines_version
    ON estimate_line_items(version_id);
"""


@dataclass(frozen=True)
class VersionSummary:
    id: int
    project_id: str
    label: str
    created_at: str
    total_cost: float
    total_area: float
    total_volume: float
    area_unit: str
    volume_unit: str
    currency: str
    notes: str
    line_count: int


@dataclass(frozen=True)
class StoredLineItem:
    space_id: str
    space_name: str
    material_id: str
    material_name: str
    quantity_kind: str
    raw_quantity: float
    waste_fraction: float
    extended_quantity: float
    quantity_unit: str
    unit_price: float
    price_unit: str
    cost: float
    plan_area: float
    area_unit: str
    assembly_id: str | None = None
    assembly_name: str | None = None


@dataclass(frozen=True)
class StoredVersion:
    summary: VersionSummary
    line_items: tuple[StoredLineItem, ...]


LineDiffStatus = Literal["added", "removed", "changed", "unchanged"]


@dataclass(frozen=True)
class LineDiff:
    space_id: str
    space_name: str
    status: LineDiffStatus
    old_cost: float | None
    new_cost: float | None
    old_area: float | None
    new_area: float | None

    @property
    def delta_cost(self) -> float:
        return float(self.new_cost or 0.0) - float(self.old_cost or 0.0)

    @property
    def delta_area(self) -> float:
        return float(self.new_area or 0.0) - float(self.old_area or 0.0)


@dataclass(frozen=True)
class VersionDiff:
    old_id: int
    new_id: int
    old_label: str
    new_label: str
    delta_total_cost: float
    delta_total_area: float
    lines: tuple[LineDiff, ...]


def default_db_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "estimates.sqlite"


class EstimateVersionStore:
    """Persist estimate snapshots and compute diffs between versions."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save(
        self,
        result: ProjectEstimateResult,
        *,
        project_id: str = "default",
        label: str | None = None,
        notes: str = "",
    ) -> VersionSummary:
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if label is None or not label.strip():
            label = f"Estimate {created}"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO estimate_versions (
                    project_id, label, created_at, total_cost, total_area,
                    total_volume, area_unit, volume_unit, currency, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    label.strip(),
                    created,
                    float(result.total_cost),
                    float(result.total_area),
                    float(result.total_volume),
                    result.area_unit,
                    result.volume_unit,
                    result.currency,
                    notes,
                ),
            )
            version_id = int(cur.lastrowid)
            for item in result.line_items:
                self._insert_line(conn, version_id, item)
            conn.commit()
        loaded = self.get(version_id)
        assert loaded is not None
        return loaded.summary

    def _insert_line(
        self, conn: sqlite3.Connection, version_id: int, item: CostLineItem
    ) -> None:
        conn.execute(
            """
            INSERT INTO estimate_line_items (
                version_id, space_id, space_name, material_id, material_name,
                quantity_kind, raw_quantity, waste_fraction, extended_quantity,
                quantity_unit, unit_price, price_unit, cost, plan_area, area_unit,
                assembly_id, assembly_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version_id,
                item.space_id,
                item.space_name,
                item.material_id,
                item.material_name,
                item.quantity_kind,
                float(item.raw_quantity),
                float(item.waste_fraction),
                float(item.extended_quantity),
                item.quantity_unit,
                float(item.unit_price),
                item.price_unit,
                float(item.cost),
                float(item.plan_area),
                item.area_unit,
                item.assembly_id,
                item.assembly_name,
            ),
        )

    def list_versions(self, project_id: str = "default") -> list[VersionSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.*,
                       (SELECT COUNT(*) FROM estimate_line_items li
                        WHERE li.version_id = v.id) AS line_count
                FROM estimate_versions v
                WHERE v.project_id = ?
                ORDER BY v.id DESC
                """,
                (project_id,),
            ).fetchall()
        return [self._summary_from_row(row) for row in rows]

    def get(self, version_id: int) -> StoredVersion | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT v.*,
                       (SELECT COUNT(*) FROM estimate_line_items li
                        WHERE li.version_id = v.id) AS line_count
                FROM estimate_versions v
                WHERE v.id = ?
                """,
                (version_id,),
            ).fetchone()
            if row is None:
                return None
            lines = conn.execute(
                """
                SELECT * FROM estimate_line_items
                WHERE version_id = ?
                ORDER BY id
                """,
                (version_id,),
            ).fetchall()
        return StoredVersion(
            summary=self._summary_from_row(row),
            line_items=tuple(self._line_from_row(r) for r in lines),
        )

    def delete(self, version_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM estimate_versions WHERE id = ?", (version_id,)
            )
            conn.commit()
            return cur.rowcount > 0

    def diff(self, old_id: int, new_id: int) -> VersionDiff:
        old = self.get(old_id)
        new = self.get(new_id)
        if old is None or new is None:
            raise KeyError(f"missing version(s): old={old_id} new={new_id}")

        old_by_space = {li.space_id: li for li in old.line_items}
        new_by_space = {li.space_id: li for li in new.line_items}
        space_ids = sorted(set(old_by_space) | set(new_by_space))
        lines: list[LineDiff] = []
        for space_id in space_ids:
            o = old_by_space.get(space_id)
            n = new_by_space.get(space_id)
            if o is None and n is not None:
                lines.append(
                    LineDiff(
                        space_id=space_id,
                        space_name=n.space_name,
                        status="added",
                        old_cost=None,
                        new_cost=n.cost,
                        old_area=None,
                        new_area=n.plan_area,
                    )
                )
            elif o is not None and n is None:
                lines.append(
                    LineDiff(
                        space_id=space_id,
                        space_name=o.space_name,
                        status="removed",
                        old_cost=o.cost,
                        new_cost=None,
                        old_area=o.plan_area,
                        new_area=None,
                    )
                )
            else:
                assert o is not None and n is not None
                changed = (
                    abs(o.cost - n.cost) > 1e-9
                    or abs(o.plan_area - n.plan_area) > 1e-9
                    or abs(o.unit_price - n.unit_price) > 1e-9
                    or abs(o.waste_fraction - n.waste_fraction) > 1e-12
                )
                lines.append(
                    LineDiff(
                        space_id=space_id,
                        space_name=n.space_name,
                        status="changed" if changed else "unchanged",
                        old_cost=o.cost,
                        new_cost=n.cost,
                        old_area=o.plan_area,
                        new_area=n.plan_area,
                    )
                )

        return VersionDiff(
            old_id=old_id,
            new_id=new_id,
            old_label=old.summary.label,
            new_label=new.summary.label,
            delta_total_cost=new.summary.total_cost - old.summary.total_cost,
            delta_total_area=new.summary.total_area - old.summary.total_area,
            lines=tuple(lines),
        )

    @staticmethod
    def format_diff(diff: VersionDiff) -> str:
        lines = [
            f"Diff: “{diff.old_label}” (#{diff.old_id}) → "
            f"“{diff.new_label}” (#{diff.new_id})",
            f"Δ total cost: ${diff.delta_total_cost:+,.2f}",
            f"Δ total area: {diff.delta_total_area:+.2f}",
            "",
        ]
        for line in diff.lines:
            if line.status == "unchanged":
                continue
            if line.status == "added":
                lines.append(
                    f"+ {line.space_name}: ${line.new_cost:,.2f} "
                    f"({line.new_area:.2f} sq ft)"
                )
            elif line.status == "removed":
                lines.append(
                    f"- {line.space_name}: was ${line.old_cost:,.2f} "
                    f"({line.old_area:.2f} sq ft)"
                )
            else:
                lines.append(
                    f"~ {line.space_name}: ${line.old_cost:,.2f} → "
                    f"${line.new_cost:,.2f} (Δ ${line.delta_cost:+,.2f})"
                )
        if len(lines) == 4:
            lines.append("(no line-item changes)")
        return "\n".join(lines)

    @staticmethod
    def _summary_from_row(row: sqlite3.Row) -> VersionSummary:
        return VersionSummary(
            id=int(row["id"]),
            project_id=row["project_id"],
            label=row["label"],
            created_at=row["created_at"],
            total_cost=float(row["total_cost"]),
            total_area=float(row["total_area"]),
            total_volume=float(row["total_volume"]),
            area_unit=row["area_unit"],
            volume_unit=row["volume_unit"],
            currency=row["currency"],
            notes=row["notes"] or "",
            line_count=int(row["line_count"]),
        )

    @staticmethod
    def _line_from_row(row: sqlite3.Row) -> StoredLineItem:
        return StoredLineItem(
            space_id=row["space_id"],
            space_name=row["space_name"],
            material_id=row["material_id"],
            material_name=row["material_name"],
            quantity_kind=row["quantity_kind"],
            raw_quantity=float(row["raw_quantity"]),
            waste_fraction=float(row["waste_fraction"]),
            extended_quantity=float(row["extended_quantity"]),
            quantity_unit=row["quantity_unit"],
            unit_price=float(row["unit_price"]),
            price_unit=row["price_unit"],
            cost=float(row["cost"]),
            plan_area=float(row["plan_area"]),
            area_unit=row["area_unit"],
            assembly_id=row["assembly_id"],
            assembly_name=row["assembly_name"],
        )
