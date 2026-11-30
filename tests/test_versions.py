"""Versioned estimate store: save, list, load, delete, diff, query cache.

Store tests run against SQLite always and against PostgreSQL when
``ESTIMATES_TEST_DATABASE_URL`` points at a disposable database.
"""

from __future__ import annotations

import os

import pytest

from engine import (
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)
from workbench.versions import EstimateVersionStore, QueryCache

PG_URL = os.environ.get("ESTIMATES_TEST_DATABASE_URL")


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        s = EstimateVersionStore(tmp_path / "est.sqlite")
    else:
        if not PG_URL:
            pytest.skip("ESTIMATES_TEST_DATABASE_URL not set")
        import psycopg

        with psycopg.connect(PG_URL, autocommit=True) as conn:
            conn.execute("DROP TABLE IF EXISTS estimate_line_items, estimate_versions")
        s = EstimateVersionStore(PG_URL)
    yield s
    s.close()


def _rect(w: float, h: float) -> list[list[float]]:
    return [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]


def _estimate_kitchen_bath(
    *, kitchen_price: float = 3.5, waste: float = 0.1
) -> ProjectEstimateResult:
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="kitchen",
                    name="Kitchen",
                    polygon=_rect(10, 12),
                    material_id="vinyl",
                ),
                Space(
                    id="bath",
                    name="Bath",
                    polygon=_rect(5, 8),
                    material_id="tile",
                ),
            ],
            materials=[
                MaterialRule(
                    id="vinyl",
                    name="Vinyl",
                    unit_price=kitchen_price,
                    waste_fraction=waste,
                ),
                MaterialRule(
                    id="tile",
                    name="Tile",
                    unit_price=8.0,
                    waste_fraction=waste,
                ),
            ],
        )
    )
    assert isinstance(result, ProjectEstimateResult)
    return result


def test_save_list_get_delete(store):
    result = _estimate_kitchen_bath()
    summary = store.save(result, project_id="demo", label="baseline")
    assert summary.id >= 1
    assert summary.label == "baseline"
    assert summary.total_cost == pytest.approx(result.total_cost)
    assert summary.line_count == 2

    listed = store.list_versions("demo")
    assert len(listed) == 1
    assert listed[0].id == summary.id

    loaded = store.get(summary.id)
    assert loaded is not None
    assert len(loaded.line_items) == 2
    by_space = {li.space_id: li for li in loaded.line_items}
    assert by_space["kitchen"].cost == pytest.approx(462.0)

    assert store.delete(summary.id) is True
    assert store.get(summary.id) is None
    assert store.list_versions("demo") == []


def test_diff_detects_price_change(store):
    v1 = store.save(_estimate_kitchen_bath(kitchen_price=3.5), label="v1")
    v2 = store.save(_estimate_kitchen_bath(kitchen_price=4.0), label="v2")
    diff = store.diff(v1.id, v2.id)
    assert diff.delta_total_cost == pytest.approx(120 * 1.1 * 0.5)
    kitchen = next(line for line in diff.lines if line.space_id == "kitchen")
    assert kitchen.status == "changed"
    assert kitchen.delta_cost == pytest.approx(66.0)
    bath = next(line for line in diff.lines if line.space_id == "bath")
    assert bath.status == "unchanged"
    text = EstimateVersionStore.format_diff(diff)
    assert "Kitchen" in text
    assert "Δ total cost" in text


def test_diff_added_and_removed_spaces(store):
    base = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="a",
                    name="A",
                    polygon=_rect(10, 10),
                    material_id="m",
                )
            ],
            materials=[MaterialRule(id="m", name="M", unit_price=2.0)],
        )
    )
    assert isinstance(base, ProjectEstimateResult)
    expanded = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="a",
                    name="A",
                    polygon=_rect(10, 10),
                    material_id="m",
                ),
                Space(
                    id="b",
                    name="B",
                    polygon=_rect(5, 5),
                    material_id="m",
                ),
            ],
            materials=[MaterialRule(id="m", name="M", unit_price=2.0)],
        )
    )
    assert isinstance(expanded, ProjectEstimateResult)
    old = store.save(base, label="one-room")
    new = store.save(expanded, label="two-rooms")
    diff = store.diff(old.id, new.id)
    statuses = {line.space_id: line.status for line in diff.lines}
    assert statuses["a"] == "unchanged"
    assert statuses["b"] == "added"
    # Reverse: B removed
    reverse = store.diff(new.id, old.id)
    rev = {line.space_id: line.status for line in reverse.lines}
    assert rev["b"] == "removed"


def test_reads_are_cached_and_writes_invalidate(store):
    v1 = store.save(_estimate_kitchen_bath(), project_id="p", label="v1")
    store.cache.hits = store.cache.misses = 0

    first = store.list_versions("p")
    again = store.list_versions("p")
    assert first == again
    assert (store.cache.hits, store.cache.misses) == (1, 1)

    # save() already loaded v1, so every read below is served from cache.
    store.get(v1.id)
    store.get(v1.id)
    store.diff(v1.id, v1.id)
    assert (store.cache.hits, store.cache.misses) == (5, 1)

    store.save(_estimate_kitchen_bath(kitchen_price=4.0), project_id="p", label="v2")
    assert [s.label for s in store.list_versions("p")] == ["v2", "v1"]

    store.delete(v1.id)
    assert [s.label for s in store.list_versions("p")] == ["v2"]
    assert store.get(v1.id) is None


def test_query_cache_ttl_and_lru():
    clock = [0.0]
    cache = QueryCache(max_entries=2, ttl_s=10.0)
    import workbench.versions as versions

    real_monotonic = versions.time.monotonic
    versions.time.monotonic = lambda: clock[0]
    try:
        loads: list[str] = []

        def loader(key: str):
            return lambda: loads.append(key) or key

        cache.get_or_load("a", loader("a"))
        cache.get_or_load("b", loader("b"))
        cache.get_or_load("a", loader("a"))
        cache.get_or_load("c", loader("c"))  # evicts least-recent "b"
        cache.get_or_load("b", loader("b"))
        assert loads == ["a", "b", "c", "b"]

        clock[0] = 11.0
        cache.get_or_load("b", loader("b"))  # expired
        assert loads[-1] == "b" and len(loads) == 5
    finally:
        versions.time.monotonic = real_monotonic
