import gc
import math

import pytest
import sqlalchemy
from sqlalchemy.pool import StaticPool

import backend.db.price_history_store as module
from backend.db.price_history_store import PriceHistoryStore

PID = "src-a"
OTHER = "src-b"


def make_store():
    engine = sqlalchemy.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # Create any declared tables in the in-memory database.
    for obj in gc.get_objects():
        if issubclass(type(obj), sqlalchemy.MetaData):
            obj.create_all(engine)
    return PriceHistoryStore(engine=engine)


def stored(store, pid=PID):
    return sorted((row["date"], row["price"]) for row in store.series(pid))


def point(date, price):
    return {"date": date, "price": price}


def set_cap(monkeypatch, value):
    name = "_MAX_POINTS_PER_INSTRUMENT"
    targets = [t for t in (module, PriceHistoryStore) if hasattr(t, name)]
    assert targets, "documented cap constant not found"
    for target in targets:
        monkeypatch.setattr(target, name, value)


def test_inserts_points_given_in_any_order_and_returns_count():
    store = make_store()
    count = store.record_backfill_series(
        PID,
        [
            point("2024-01-04", 12.5),
            point("2024-01-02", 10.0),
            point("2024-01-03", 11.0),
        ],
    )
    assert count == 3  # three distinct valid dates
    assert stored(store) == [
        ("2024-01-02", 10.0),
        ("2024-01-03", 11.0),
        ("2024-01-04", 12.5),
    ]


def test_empty_points_writes_nothing():
    store = make_store()
    assert store.record_backfill_series(PID, []) == 0  # no points
    assert stored(store) == []


def test_existing_live_point_is_preserved():
    store = make_store()
    store.record(PID, 100.0, day="2024-01-02", source="live")
    count = store.record_backfill_series(
        PID, [point("2024-01-02", 50.0), point("2024-01-03", 60.0)]
    )
    assert count == 1  # 2 points - 1 existing date
    assert stored(store) == [("2024-01-02", 100.0), ("2024-01-03", 60.0)]


def test_prior_backfill_is_preserved():
    store = make_store()
    first = store.record_backfill_series(PID, [point("2024-01-02", 10.0)])
    second = store.record_backfill_series(PID, [point("2024-01-02", 20.0)])
    assert first == 1  # one new date
    assert second == 0  # date already present
    assert stored(store) == [("2024-01-02", 10.0)]


def test_repeated_date_within_points_first_occurrence_wins():
    store = make_store()
    count = store.record_backfill_series(
        PID,
        [
            point("2024-01-02", 10.0),
            point("2024-01-03", 30.0),
            point("2024-01-02", 20.0),
        ],
    )
    assert count == 2  # 3 points - 1 repeat
    assert stored(store) == [("2024-01-02", 10.0), ("2024-01-03", 30.0)]


@pytest.mark.parametrize(
    "bad_price",
    [math.nan, math.inf, -math.inf, 0.0, -5.0, 1e300],
)
def test_invalid_price_is_dropped_and_not_counted(bad_price):
    store = make_store()
    count = store.record_backfill_series(
        PID, [point("2024-01-02", bad_price), point("2024-01-03", 7.0)]
    )
    assert count == 1  # 2 points - 1 invalid
    assert stored(store) == [("2024-01-03", 7.0)]


def test_other_instrument_is_independent():
    store = make_store()
    store.record(OTHER, 99.0, day="2024-01-02", source="live")
    count = store.record_backfill_series(PID, [point("2024-01-02", 5.0)])
    assert count == 1  # the date is taken only for the other instrument
    assert stored(store, PID) == [("2024-01-02", 5.0)]
    assert stored(store, OTHER) == [("2024-01-02", 99.0)]


def test_cap_keeps_newest_and_count_is_before_trimming(monkeypatch):
    set_cap(monkeypatch, 3)
    store = make_store()
    count = store.record_backfill_series(
        PID,
        [
            point("2024-01-05", 5.0),
            point("2024-01-01", 1.0),
            point("2024-01-04", 4.0),
            point("2024-01-02", 2.0),
            point("2024-01-03", 3.0),
        ],
    )
    assert count == 5  # five new dates, counted before the cap of 3
    assert stored(store) == [
        ("2024-01-03", 3.0),
        ("2024-01-04", 4.0),
        ("2024-01-05", 5.0),
    ]


def test_cap_applies_to_existing_and_new_points_together(monkeypatch):
    set_cap(monkeypatch, 3)
    store = make_store()
    store.record_backfill_series(
        PID, [point("2024-01-03", 3.0), point("2024-01-04", 4.0)]
    )
    count = store.record_backfill_series(
        PID, [point("2024-01-01", 1.0), point("2024-01-02", 2.0)]
    )
    assert count == 2  # two new dates, even though one is then trimmed
    # 4 dates in total, cap 3: the oldest (01-01) is removed
    assert stored(store) == [
        ("2024-01-02", 2.0),
        ("2024-01-03", 3.0),
        ("2024-01-04", 4.0),
    ]


# NOT SETTLED: the price ceiling has no stated value or unit (the tests only use 1e300 as clearly above it); what is the largest accepted price?
# NOT SETTLED: if the first occurrence of a repeated date has an invalid price and a later one is valid, is the later one written or is the date skipped?
