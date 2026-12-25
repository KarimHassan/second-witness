import numpy as np
import pytest

from backend.services.watch_stats import bench_today

BENCH = [("2024-03-04", 80.0), ("2024-03-05", 90.0), ("2024-03-06", 200.0)]


def test_live_price_is_returned():
    # live price is available, so the level is 215.5
    assert bench_today(BENCH, None, 215.5) == pytest.approx(215.5)


def test_live_price_takes_precedence_over_day_move():
    # live price 215.5 wins over 200 * 1.02 = 204
    assert bench_today(BENCH, 2.0, 215.5) == pytest.approx(215.5)


def test_live_price_does_not_need_history():
    # live price is available, so no close is needed: 215.5
    assert bench_today([], 2.0, 215.5) == pytest.approx(215.5)


def test_last_close_moved_up():
    # 200 * (1 + 2/100) = 204
    assert bench_today(BENCH, 2.0, None) == pytest.approx(204.0)


def test_last_close_moved_down():
    # 200 * (1 - 3/100) = 194
    assert bench_today(BENCH, -3.0, None) == pytest.approx(194.0)


def test_fractional_percent_is_in_percent_units():
    # 200 * (1 + 0.5/100) = 201
    assert bench_today(BENCH, 0.5, None) == pytest.approx(201.0)


def test_flat_day_returns_last_close():
    # 200 * (1 + 0/100) = 200
    assert bench_today(BENCH, 0.0, None) == pytest.approx(200.0)


def test_single_close_history():
    # 50 * (1 + 10/100) = 55
    assert bench_today([("2024-03-06", 50.0)], 10.0, None) == pytest.approx(55.0)


@pytest.mark.parametrize(
    "day, expected",
    [
        (1.0, 1262.5),    # 1250 * 1.01 = 1262.5
        (-1.0, 1237.5),   # 1250 * 0.99 = 1237.5
        (12.0, 1400.0),   # 1250 * 1.12 = 1400
        (-20.0, 1000.0),  # 1250 * 0.80 = 1000
    ],
)
def test_various_day_moves(day, expected):
    bench = [("2024-03-05", 1000.0), ("2024-03-06", 1250.0)]
    assert bench_today(bench, day, None) == pytest.approx(expected)


def test_long_history_uses_only_last_close():
    dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-04-10"))
    closes = np.linspace(100.0, 400.0, len(dates))  # final value is 400
    bench = [(str(d), float(c)) for d, c in zip(dates, closes)]
    # 400 * (1 + 1.5/100) = 406
    assert bench_today(bench, 1.5, None) == pytest.approx(406.0)


def test_input_history_is_not_modified():
    bench = list(BENCH)
    # 200 * 1.02 = 204
    assert bench_today(bench, 2.0, None) == pytest.approx(204.0)
    assert bench == BENCH


# NOT SETTLED: no live price and `bench_day` is None, so should the function return the unmoved last close or None?
# NOT SETTLED: if the last entry in `bench` is already dated today and there is no live price, should it be returned as is or moved again by `bench_day`?
