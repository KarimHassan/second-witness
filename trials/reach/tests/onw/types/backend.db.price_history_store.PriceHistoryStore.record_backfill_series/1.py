import datetime as dt
import math

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.price_history_store as module
from backend.db.price_history_store import PriceHistoryStore

PID = "instrument-a"
OTHER = "instrument-b"


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    yield PriceHistoryStore(engine=engine)
    engine.dispose()


def pt(date, price):
    return {"date": date, "price": price}


def stored(store, pid=PID):
    rows = store.series(pid)
    dates = [row["date"] for row in rows]
    assert len(dates) == len(set(dates))  # one point per date
    return {row["date"]: row["price"] for row in rows}


def max_points():
    name = "_MAX_POINTS_PER_INSTRUMENT"
    if hasattr(PriceHistoryStore, name):
        return getattr(PriceHistoryStore, name)
    return getattr(module, name)


def days_from(start, n):
    return [(start + dt.timedelta(days=i)).isoformat() for i in range(n)]


def test_inserts_all_new_points_and_returns_count(store):
    points = [pt("2024-01-02", 10.0), pt("2024-01-03", 11.0), pt("2024-01-04", 12.0)]
    # 3 distinct valid dates, empty store -> 3
    assert store.record_backfill_series(PID, points) == 3
    assert stored(store) == {"2024-01-02": 10.0, "2024-01-03": 11.0, "2024-01-04": 12.0}


def test_accepts_points_in_any_order(store):
    points = [pt("2024-03-05", 5.0), pt("2024-03-01", 1.0), pt("2024-03-03", 3.0)]
    # 3 distinct valid dates -> 3
    assert store.record_backfill_series(PID, points) == 3
    assert stored(store) == {"2024-03-01": 1.0, "2024-03-03": 3.0, "2024-03-05": 5.0}
    assert store.earliest_date() == "2024-03-01"  # minimum of the three dates
    assert store.latest_date() == "2024-03-05"  # maximum of the three dates


def test_empty_list_writes_nothing(store):
    assert store.record_backfill_series(PID, []) == 0  # no points -> 0
    assert stored(store) == {}


def test_preserves_existing_live_point(store):
    store.record(PID, 100.0, day="2024-02-01", source="live")
    points = [pt("2024-02-01", 55.0), pt("2024-02-02", 56.0)]
    # 2 supplied - 1 already present = 1
    assert store.record_backfill_series(PID, points) == 1
    # 02-01 keeps the live 100.0; 02-02 is new
    assert stored(store) == {"2024-02-01": 100.0, "2024-02-02": 56.0}


def test_preserves_prior_backfill(store):
    first = [pt("2024-02-01", 1.0), pt("2024-02-02", 2.0)]
    second = [pt("2024-02-02", 20.0), pt("2024-02-03", 30.0)]
    assert store.record_backfill_series(PID, first) == 2  # 2 new
    assert store.record_backfill_series(PID, second) == 1  # only 02-03 is new
    assert stored(store) == {"2024-02-01": 1.0, "2024-02-02": 2.0, "2024-02-03": 30.0}


def test_repeating_same_call_adds_nothing(store):
    points = [pt("2024-02-01", 1.0), pt("2024-02-02", 2.0)]
    assert store.record_backfill_series(PID, points) == 2  # 2 new
    assert store.record_backfill_series(PID, points) == 0  # 2 - 2 present = 0
    assert stored(store) == {"2024-02-01": 1.0, "2024-02-02": 2.0}


def test_repeated_date_within_points_first_wins(store):
    points = [
        pt("2024-04-01", 7.0),
        pt("2024-04-02", 8.0),
        pt("2024-04-01", 9.0),
        pt("2024-04-01", 6.0),
    ]
    # distinct dates: 04-01, 04-02 -> 2
    assert store.record_backfill_series(PID, points) == 2
    # first occurrence of 04-01 is 7.0
    assert stored(store) == {"2024-04-01": 7.0, "2024-04-02": 8.0}


@pytest.mark.parametrize(
    "bad",
    [math.nan, math.inf, -math.inf, 0.0, -0.0, -5.0, 1e300, float(np.float64("nan"))],
)
def test_drops_invalid_price(store, bad):
    points = [pt("2024-05-01", 10.0), pt("2024-05-02", bad), pt("2024-05-03", 12.0)]
    # 3 supplied - 1 invalid = 2
    assert store.record_backfill_series(PID, points) == 2
    assert stored(store) == {"2024-05-01": 10.0, "2024-05-03": 12.0}


def test_all_invalid_returns_zero(store):
    points = [pt("2024-05-01", 0.0), pt("2024-05-02", -1.0), pt("2024-05-03", math.nan)]
    assert store.record_backfill_series(PID, points) == 0  # 3 - 3 invalid = 0
    assert stored(store) == {}


def test_small_positive_and_fractional_prices_kept(store):
    points = [pt("2024-05-01", 0.0001), pt("2024-05-02", 123.456)]
    assert store.record_backfill_series(PID, points) == 2  # both finite and positive
    result = stored(store)
    assert result["2024-05-01"] == pytest.approx(0.0001)
    assert result["2024-05-02"] == pytest.approx(123.456)


def test_instruments_are_independent(store):
    store.record(OTHER, 500.0, day="2024-06-01", source="live")
    # 06-01 exists only for OTHER, so it is new for PID -> 1
    assert store.record_backfill_series(PID, [pt("2024-06-01", 5.0)]) == 1
    assert stored(store) == {"2024-06-01": 5.0}
    assert stored(store, OTHER) == {"2024-06-01": 500.0}


def test_backfilled_points_visible_to_as_of_maps(store):
    store.record_backfill_series(PID, [pt("2024-07-01", 3.0), pt("2024-07-05", 4.0)])
    result = store.as_of_maps(["2024-07-03", "2024-07-05"])
    assert result["2024-07-03"][PID] == 3.0  # latest on or before 07-03 is 07-01
    assert result["2024-07-05"][PID] == 4.0  # 07-05 itself


def test_cap_keeps_newest_and_count_is_before_trim(store):
    cap = max_points()
    extra = 3
    dates = days_from(dt.date(1900, 1, 1), cap + extra)
    points = [pt(d, float(i + 1)) for i, d in enumerate(dates)]
    points.reverse()  # input order must not decide which are newest
    # all cap + 3 dates are new, counted before trimming
    assert store.record_backfill_series(PID, points) == cap + extra
    result = stored(store)
    assert len(result) == cap  # trimmed to the cap
    assert sorted(result) == dates[extra:]  # the 3 oldest are dropped
    assert result[dates[-1]] == float(cap + extra)  # price = index + 1
    assert result[dates[extra]] == float(extra + 1)  # index 3 -> 4.0


def test_cap_applies_to_combined_old_and_new_points(store):
    cap = max_points()
    dates = days_from(dt.date(1900, 1, 1), cap + 2)
    # fill exactly to the cap with the newest `cap` dates
    assert store.record_backfill_series(PID, [pt(d, 1.0) for d in dates[2:]]) == cap
    # two older dates are new (count 2), then trimmed as the oldest
    assert store.record_backfill_series(PID, [pt(d, 2.0) for d in dates[:2]]) == 2
    assert sorted(stored(store)) == dates[2:]


# NOT SETTLED: when a date's first occurrence in `points` has an invalid price and a later one is valid, is the later one written, or does the invalid first occurrence still claim the date?
