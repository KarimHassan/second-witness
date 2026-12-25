import numpy as np
import pytest

from backend.services.watch_stats import bench_today

BENCH = [("2026-12-21", 90.0), ("2026-12-22", 95.0), ("2026-12-23", 200.0)]


def test_live_price_is_returned():
    # live price given, so the level is 210.0
    assert bench_today(BENCH, 1.5, 210.0) == pytest.approx(210.0)


def test_live_price_takes_precedence_over_day_move():
    # live price 150.0 wins over 200 * 1.10 = 220.0
    assert bench_today(BENCH, 10.0, 150.0) == pytest.approx(150.0)


def test_live_price_without_day_move():
    # live price given, so the level is 205.5
    assert bench_today(BENCH, None, 205.5) == pytest.approx(205.5)


def test_live_price_without_history():
    # live price needs no close, so the level is 123.0
    assert bench_today([], None, 123.0) == pytest.approx(123.0)


def test_positive_day_move_applied_to_last_close():
    # 200 * (1 + 2/100) = 204.0
    assert bench_today(BENCH, 2.0, None) == pytest.approx(204.0)


def test_negative_day_move_applied_to_last_close():
    # 200 * (1 - 3/100) = 194.0
    assert bench_today(BENCH, -3.0, None) == pytest.approx(194.0)


def test_fractional_percent_is_in_percent_units():
    # 200 * (1 + 0.5/100) = 201.0
    assert bench_today(BENCH, 0.5, None) == pytest.approx(201.0)


def test_zero_day_move_gives_last_close():
    # 200 * (1 + 0/100) = 200.0
    assert bench_today(BENCH, 0.0, None) == pytest.approx(200.0)


def test_single_close_history():
    # 80 * (1 + 25/100) = 100.0
    assert bench_today([("2026-12-23", 80.0)], 25.0, None) == pytest.approx(100.0)


def test_only_last_close_matters():
    # both histories end at 50, so 50 * (1 + 4/100) = 52.0
    first = bench_today([("2026-12-22", 10.0), ("2026-12-23", 50.0)], 4.0, None)
    second = bench_today([("2026-12-22", 999.0), ("2026-12-23", 50.0)], 4.0, None)
    assert np.allclose([first, second], [52.0, 52.0])


def test_input_history_is_not_modified():
    bench = list(BENCH)
    # 200 * (1 + 1/100) = 202.0
    assert bench_today(bench, 1.0, None) == pytest.approx(202.0)
    assert bench == BENCH


# NOT SETTLED: no live price and today's % is None, should the function return the unmoved last close or None?
# NOT SETTLED: the history's final entry may already be dated today, should today's % then be applied to the previous close, or not applied at all?
