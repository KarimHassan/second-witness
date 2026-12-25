import numpy as np
import pytest

from backend.services.watch_stats import bench_today


BENCH = [("2026-12-21", 90.0), ("2026-12-22", 95.0), ("2026-12-23", 100.0)]


def test_live_price_is_returned():
    # live price is given, so the level is 103.25
    assert bench_today(BENCH, 1.5, 103.25) == pytest.approx(103.25)


def test_live_price_takes_precedence_over_percent_move():
    # live price 250.0, not 100 * (1 + 10/100) = 110
    assert bench_today(BENCH, 10.0, 250.0) == pytest.approx(250.0)


def test_live_price_without_percent():
    # live price is given, so the level is 101.0
    assert bench_today(BENCH, None, 101.0) == pytest.approx(101.0)


def test_live_price_without_history():
    # live price is given, so no close is needed: 42.0
    assert bench_today([], None, 42.0) == pytest.approx(42.0)


def test_positive_percent_moves_last_close_up():
    # 100 * (1 + 1.5/100) = 101.5
    assert bench_today(BENCH, 1.5, None) == pytest.approx(101.5)


def test_negative_percent_moves_last_close_down():
    # 100 * (1 - 2.0/100) = 98.0
    assert bench_today(BENCH, -2.0, None) == pytest.approx(98.0)


def test_zero_percent_leaves_last_close():
    # 100 * (1 + 0/100) = 100.0
    assert bench_today(BENCH, 0.0, None) == pytest.approx(100.0)


def test_fractional_percent_is_in_percent_units():
    # 100 * (1 + 0.5/100) = 100.5
    assert bench_today(BENCH, 0.5, None) == pytest.approx(100.5)


def test_only_last_close_is_used():
    bench = [("2026-12-22", 500.0), ("2026-12-23", 80.0)]
    # 80 * (1 + 25/100) = 100.0
    assert bench_today(bench, 25.0, None) == pytest.approx(100.0)


def test_single_close():
    # 200 * (1 + 3/100) = 206.0
    assert bench_today([("2026-12-23", 200.0)], 3.0, None) == pytest.approx(206.0)


def test_many_moves_match_percent_arithmetic():
    moves = np.array([-7.5, -0.25, 0.75, 4.0, 12.0])
    # 100 * (1 + m/100) = 92.5, 99.75, 100.75, 104.0, 112.0
    expected = [92.5, 99.75, 100.75, 104.0, 112.0]
    actual = [bench_today(BENCH, float(m), None) for m in moves]
    np.testing.assert_allclose(actual, expected)


def test_no_live_price_and_no_history_gives_none():
    # no live price and no last close to move, so there is no level
    assert bench_today([], 1.0, None) is None


def test_input_history_is_not_modified():
    bench = list(BENCH)
    bench_today(bench, 1.5, None)
    assert bench == BENCH


# NOT SETTLED: there is no live price and `bench_day` is None, so should the result be the unmoved last close or None?
# NOT SETTLED: if the last entry in `bench` is already today's close, should today's % still be applied to it, or to the previous close?
