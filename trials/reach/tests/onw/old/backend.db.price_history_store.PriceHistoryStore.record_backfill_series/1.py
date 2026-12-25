import math
import sys

import numpy as np
import pytest
from sqlalchemy import MetaData, create_engine
from sqlalchemy.pool import StaticPool

from backend.db.price_history_store import PriceHistoryStore

MODULE = sys.modules[PriceHistoryStore.__module__]


def _create_tables(engine):
    """Create any tables visible from the store's module in the in-memory DB."""
    for obj in list(vars(MODULE).values()):
        if isinstance(obj, MetaData):
            obj.create_all(engine)
        else:
            metadata = getattr(obj, "metadata", None)
            if isinstance(metadata, MetaData):
                metadata.create_all(engine)


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _create_tables(engine)
    yield PriceHistoryStore(engine=engine)
    engine.dispose()


def _rows(store, pid):
    return sorted(store.series(pid), key=lambda row: row["date"])


def _prices(store, pid):
    return {row["date"]: row["price"] for row in store.series(pid)}


def _set_cap(monkeypatch, value):
    name = "_MAX_POINTS_PER_INSTRUMENT"
    targets = [t for t in (MODULE, PriceHistoryStore) if hasattr(t, name)]
    assert targets, "documented cap constant was not found"
    for target in targets:
        monkeypatch.setattr(target, name, value)


def test_inserts_points_given_in_any_order_and_returns_count(store):
    points = [
        {"date": "2024-01-03", "price": 12.0},
        {"date": "2024-01-01", "price": 10.0},
        {"date": "2024-01-02", "price": 11.0},
    ]
    # 3 distinct valid dates, none pre-existing -> 3
    assert store.record_backfill_series("A", points) == 3
    # each date keeps its own price
    assert _prices(store, "A") == {
        "2024-01-01": 10.0,
        "2024-01-02": 11.0,
        "2024-01-03": 12.0,
    }


def test_default_source_is_backfill(store):
    store.record_backfill_series("A", [{"date": "2024-01-01", "price": 10.0}])
    # documented default: source='backfill'
    assert [r["source"] for r in _rows(store, "A")] == ["backfill"]


def test_explicit_source_is_stored(store):
    store.record_backfill_series(
        "A", [{"date": "2024-01-01", "price": 10.0}], source="vendor"
    )
    assert [r["source"] for r in _rows(store, "A")] == ["vendor"]


def test_existing_live_close_is_preserved(store):
    store.record("A", 100.0, day="2024-01-02", source="live")
    points = [
        {"date": "2024-01-01", "price": 90.0},
        {"date": "2024-01-02", "price": 95.0},
    ]
    # 2 points - 1 already present = 1
    assert store.record_backfill_series("A", points) == 1
    rows = _rows(store, "A")
    assert [(r["date"], r["price"], r["source"]) for r in rows] == [
        ("2024-01-01", 90.0, "backfill"),
        ("2024-01-02", 100.0, "live"),
    ]


def test_prior_backfill_is_preserved_on_rerun(store):
    first = [{"date": "2024-01-01", "price": 10.0}]
    second = [{"date": "2024-01-01", "price": 20.0}]
    assert store.record_backfill_series("A", first) == 1
    # the only date already exists -> 0 new
    assert store.record_backfill_series("A", second) == 0
    assert _prices(store, "A") == {"2024-01-01": 10.0}


def test_repeated_date_in_batch_first_occurrence_wins(store):
    points = [
        {"date": "2024-01-01", "price": 10.0},
        {"date": "2024-01-02", "price": 11.0},
        {"date": "2024-01-01", "price": 99.0},
    ]
    # 3 entries - 1 repeated date = 2
    assert store.record_backfill_series("A", points) == 2
    assert len(store.series("A")) == 2
    assert _prices(store, "A") == {"2024-01-01": 10.0, "2024-01-02": 11.0}


@pytest.mark.parametrize(
    "bad_price",
    [math.nan, math.inf, -math.inf, 0.0, -5.0, 1e300, np.float64("nan")],
)
def test_invalid_prices_are_dropped(store, bad_price):
    points = [
        {"date": "2024-01-01", "price": bad_price},
        {"date": "2024-01-02", "price": 11.0},
    ]
    # 2 points - 1 invalid = 1
    assert store.record_backfill_series("A", points) == 1
    assert _prices(store, "A") == {"2024-01-02": 11.0}


def test_small_positive_price_is_kept(store):
    points = [{"date": "2024-01-01", "price": 0.01}]
    # positive and finite -> 1 written
    assert store.record_backfill_series("A", points) == 1
    assert _prices(store, "A")["2024-01-01"] == pytest.approx(0.01)


def test_other_instruments_do_not_block_or_change(store):
    store.record("B", 50.0, day="2024-01-01", source="live")
    # date exists only for B, so it is new for A -> 1
    assert (
        store.record_backfill_series("A", [{"date": "2024-01-01", "price": 10.0}])
        == 1
    )
    assert _prices(store, "A") == {"2024-01-01": 10.0}
    assert _prices(store, "B") == {"2024-01-01": 50.0}


def test_cap_keeps_newest_and_count_is_before_trim(store, monkeypatch):
    _set_cap(monkeypatch, 3)
    points = [
        {"date": f"2024-01-0{d}", "price": float(d)} for d in (4, 1, 5, 2, 3)
    ]
    # 5 new points counted before the cap trims -> 5
    assert store.record_backfill_series("A", points) == 5
    # newest 3 of days 1..5 -> days 3, 4, 5
    assert _prices(store, "A") == {
        "2024-01-03": 3.0,
        "2024-01-04": 4.0,
        "2024-01-05": 5.0,
    }


def test_cap_applies_to_existing_plus_new_points(store, monkeypatch):
    _set_cap(monkeypatch, 3)
    store.record("A", 100.0, day="2024-02-01", source="live")
    store.record("A", 101.0, day="2024-02-02", source="live")
    points = [
        {"date": "2024-01-01", "price": 1.0},
        {"date": "2024-01-02", "price": 2.0},
    ]
    # both dates are new -> 2, although only one survives
    assert store.record_backfill_series("A", points) == 2
    # 2 existing + 2 new = 4, cap 3 -> the oldest (01-01) is removed
    assert _prices(store, "A") == {
        "2024-01-02": 2.0,
        "2024-02-01": 100.0,
        "2024-02-02": 101.0,
    }


# NOT SETTLED: a date repeats in one batch and its first entry has an invalid price; should the later valid entry be written, or does the invalid first occurrence still claim the date?
