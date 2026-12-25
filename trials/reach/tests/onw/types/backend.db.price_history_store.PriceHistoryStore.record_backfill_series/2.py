import datetime as dt
import importlib

import numpy as np
import pytest
from sqlalchemy import MetaData, create_engine
from sqlalchemy.pool import StaticPool

from backend.db.price_history_store import PriceHistoryStore

SID = "src-a"


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    module = importlib.import_module("backend.db.price_history_store")
    # Create whatever schema the module exposes in the in-memory database.
    for obj in list(vars(module).values()):
        metadata = obj if isinstance(obj, MetaData) else getattr(obj, "metadata", None)
        if isinstance(metadata, MetaData):
            metadata.create_all(engine)
    yield PriceHistoryStore(engine=engine)
    engine.dispose()


def pt(date, price):
    return {"date": date, "price": price}


def stored(store, sid=SID):
    return sorted((row["date"], float(row["price"])) for row in store.series(sid))


def set_cap(monkeypatch, value):
    module = importlib.import_module("backend.db.price_history_store")
    name = "_MAX_POINTS_PER_INSTRUMENT"
    targets = [t for t in (module, PriceHistoryStore) if hasattr(t, name)]
    assert targets, "documented cap constant not found"
    for target in targets:
        monkeypatch.setattr(target, name, value)


def test_inserts_unordered_points_and_returns_count(store):
    n = store.record_backfill_series(
        SID,
        [pt("2024-03-03", 12.0), pt("2024-03-01", 10.0), pt("2024-03-02", 11.0)],
    )
    assert n == 3  # three distinct new dates
    assert stored(store) == [
        ("2024-03-01", 10.0),
        ("2024-03-02", 11.0),
        ("2024-03-03", 12.0),
    ]


def test_existing_live_close_is_preserved(store):
    store.record(SID, 50.0, day="2024-03-02", source="live")
    n = store.record_backfill_series(
        SID, [pt("2024-03-01", 10.0), pt("2024-03-02", 11.0)]
    )
    assert n == 1  # 2 offered - 1 already present
    assert stored(store) == [("2024-03-01", 10.0), ("2024-03-02", 50.0)]


def test_prior_backfill_is_preserved_on_rerun(store):
    first = store.record_backfill_series(SID, [pt("2024-03-01", 10.0)])
    second = store.record_backfill_series(
        SID, [pt("2024-03-01", 99.0), pt("2024-03-02", 11.0)]
    )
    assert first == 1  # one new date
    assert second == 1  # 2 offered - 1 already present
    assert stored(store) == [("2024-03-01", 10.0), ("2024-03-02", 11.0)]


def test_repeated_date_in_batch_first_occurrence_wins(store):
    n = store.record_backfill_series(
        SID,
        [pt("2024-03-01", 10.0), pt("2024-03-01", 20.0), pt("2024-03-02", 30.0)],
    )
    assert n == 2  # 3 offered - 1 repeated date
    assert stored(store) == [("2024-03-01", 10.0), ("2024-03-02", 30.0)]


@pytest.mark.parametrize(
    "bad", [np.nan, np.inf, -np.inf, 0.0, -5.0, 1e300]
)
def test_invalid_price_is_dropped(store, bad):
    n = store.record_backfill_series(
        SID, [pt("2024-03-01", float(bad)), pt("2024-03-02", 11.0)]
    )
    assert n == 1  # 2 offered - 1 invalid
    assert stored(store) == [("2024-03-02", 11.0)]


def test_fractional_price_is_stored_unchanged(store):
    n = store.record_backfill_series(SID, [pt("2024-03-01", 123.456789)])
    assert n == 1  # one new date
    assert stored(store)[0][1] == pytest.approx(123.456789)  # input value


def test_empty_points_writes_nothing(store):
    assert store.record_backfill_series(SID, []) == 0  # nothing offered
    assert stored(store) == []


def test_other_series_do_not_block_or_change(store):
    store.record(SID, 50.0, day="2024-03-01", source="live")
    n = store.record_backfill_series("src-b", [pt("2024-03-01", 7.0)])
    assert n == 1  # date is new for src-b
    assert stored(store) == [("2024-03-01", 50.0)]
    assert stored(store, "src-b") == [("2024-03-01", 7.0)]


def test_cap_keeps_newest_and_count_is_before_trim(store, monkeypatch):
    set_cap(monkeypatch, 3)
    start = dt.date(2024, 3, 1)
    points = [
        pt((start + dt.timedelta(days=i)).isoformat(), 10.0 + i)
        for i in (2, 0, 4, 1, 3)
    ]
    n = store.record_backfill_series(SID, points)
    assert n == 5  # five new dates, counted before trimming to 3
    assert stored(store) == [
        ("2024-03-03", 12.0),  # 10 + 2
        ("2024-03-04", 13.0),  # 10 + 3
        ("2024-03-05", 14.0),  # 10 + 4
    ]


def test_cap_applies_to_combined_existing_and_new_points(store, monkeypatch):
    set_cap(monkeypatch, 3)
    store.record_backfill_series(
        SID, [pt("2024-03-03", 13.0), pt("2024-03-04", 14.0)]
    )
    n = store.record_backfill_series(
        SID, [pt("2024-03-01", 11.0), pt("2024-03-02", 12.0)]
    )
    assert n == 2  # two new dates, even though one is then trimmed
    assert stored(store) == [  # newest 3 of the 4 dates
        ("2024-03-02", 12.0),
        ("2024-03-03", 13.0),
        ("2024-03-04", 14.0),
    ]

# NOT SETTLED: a date appears first with an invalid price and later with a valid one; is the later point written, or does the invalid first occurrence claim the date?
