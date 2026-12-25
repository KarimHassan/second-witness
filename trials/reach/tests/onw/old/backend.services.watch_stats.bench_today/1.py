import numpy as np
import pytest

from backend.services.watch_stats import bench_today

BENCH = [("2024-01-02", 90.0), ("2024-01-03", 95.0), ("2024-01-04", 200.0)]


def test_live_price_is_returned():
    # live price given, so the level is 210.0
    assert bench_today(BENCH, 1.5, 210.0) == pytest.approx(210.0)


def test_live_price_is_not_moved_again_by_day_change():
    # live price 123.0 is returned as is, not 123.0 * 1.10
    assert bench_today(BENCH, 10.0, 123.0) == pytest.approx(123.0)


def test_live_price_without_day_change():
    # live price 210.0
    assert bench_today(BENCH, None, 210.0) == pytest.approx(210.0)


def test_live_price_without_history():
    # live price 55.5 does not need a close
    assert bench_today([], None, 55.5) == pytest.approx(55.5)


def test_fallback_positive_day_change():
    # 200.0 * (1 + 1.5 / 100) = 203.0
    assert bench_today(BENCH, 1.5, None) == pytest.approx(203.0)


def test_fallback_negative_day_change():
    # 200.0 * (1 - 2.5 / 100) = 195.0
    assert bench_today(BENCH, -2.5, None) == pytest.approx(195.0)


def test_fallback_zero_day_change():
    # 200.0 * (1 + 0 / 100) = 200.0
    assert bench_today(BENCH, 0.0, None) == pytest.approx(200.0)


def test_fallback_uses_only_last_close():
    bench = [("2024-01-02", 500.0), ("2024-01-03", 80.0)]
    # 80.0 * (1 + 5 / 100) = 84.0
    assert bench_today(bench, 5.0, None) == pytest.approx(84.0)


def test_fallback_single_close():
    # 50.0 * (1 + 4 / 100) = 52.0
    assert bench_today([("2024-01-02", 50.0)], 4.0, None) == pytest.approx(52.0)


def test_fallback_accepts_numpy_floats():
    bench = [("2024-01-02", np.float64(400.0))]
    # 400.0 * (1 + 0.25 / 100) = 401.0
    assert bench_today(bench, np.float64(0.25), None) == pytest.approx(401.0)


def test_no_price_and_no_history_gives_none():
    # there is neither a live price nor a last close to move
    assert bench_today([], 1.0, None) is None


# NOT SETTLED: no live price and bench_day is None, should the result be the unmoved last close or None?
# NOT SETTLED: if the last entry in bench is already dated today, should today's % still be applied to it, or to the previous close?
