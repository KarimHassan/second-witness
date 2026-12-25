import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices


def _run(prices, loads, free_ac_wh):
    return best_uncovered_prices(
        np.array(prices, dtype=float), np.array(loads, dtype=float), float(free_ac_wh)
    )


def test_returns_one_value_per_slot():
    result = _run([10, 40, 20, 30], [100, 100, 100, 100], 50)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)


def test_empty_battery_gives_highest_future_price():
    result = _run([10, 40, 20, 30], [100, 100, 100, 100], 0)
    # slot 0: max(40, 20, 30) = 40
    # slot 1: max(20, 30) = 30
    # slot 2: max(30) = 30
    assert result[:3] == pytest.approx([40, 30, 30])


def test_stored_energy_covers_most_expensive_hour_first():
    result = _run([10, 40, 20, 30], [100, 100, 100, 100], 150)
    # slot 0: 150-100 (price 40) = 50 < 100, so price 30 is not fully covered
    # slot 1: 150-100 (price 30) = 50 < 100, so price 20 is not fully covered
    assert result[:2] == pytest.approx([30, 20])


def test_stored_energy_covers_two_expensive_hours():
    result = _run([10, 40, 20, 30], [100, 100, 100, 100], 250)
    # slot 0: 250-100 (price 40)-100 (price 30) = 50 < 100, so price 20
    assert result[0] == pytest.approx(20)


@pytest.mark.parametrize(
    "free_ac_wh, expected",
    [
        (200, 50),  # 200 < 300, so price 50 is only partly covered
        (320, 40),  # 320-300 = 20 < 50, so price 40
        (360, 30),  # 360-300-50 = 10 < 200, so price 30
    ],
)
def test_unequal_loads(free_ac_wh, expected):
    result = _run([5, 50, 40, 30], [10, 300, 50, 200], free_ac_wh)
    assert result[0] == pytest.approx(expected)


def test_past_hours_do_not_count():
    result = _run([100, 10, 20, 30], [100, 100, 100, 100], 50)
    # slots 0, 1, 2: the highest later price is 30, and 50 < 100 leaves it uncovered
    # the earlier price 100 is not in the future of slots 1 and 2
    assert result[:3] == pytest.approx([30, 30, 30])


def test_current_hour_is_not_a_future_hour():
    result = _run([90, 10, 20], [100, 100, 100], 0)
    # slot 0: later prices are 10 and 20, so 20 (its own 90 is not in the future)
    # slot 1: later price is 20
    assert result[:2] == pytest.approx([20, 20])


def test_past_load_does_not_consume_stored_energy():
    result = _run([80, 10, 60, 40], [1000, 100, 100, 100], 150)
    # slot 1: future is 60 and 40; 150-100 = 50 < 100, so price 40
    assert result[1] == pytest.approx(40)


def test_time_order_of_future_hours_does_not_matter():
    first = _run([5, 20, 40, 30], [100, 100, 100, 100], 150)
    second = _run([5, 40, 30, 20], [100, 100, 100, 100], 150)
    # slot 0: 150-100 (price 40) = 50 < 100, so price 30 in both orders
    assert first[0] == pytest.approx(30)
    assert second[0] == pytest.approx(30)


def test_loads_move_with_their_prices():
    result = _run([1, 20, 50, 30], [10, 500, 100, 100], 250)
    # slot 0: 250-100 (price 50)-100 (price 30) = 50 < 500, so price 20
    assert result[0] == pytest.approx(20)


def test_hour_without_load_needs_no_energy():
    result = _run([1, 50, 30], [10, 0, 100], 40)
    # slot 0: price 50 has no load to cover; 40 < 100, so price 30
    assert result[0] == pytest.approx(30)


# NOT SETTLED: the value for a slot with no uncovered future hour (the last slot, or all later load covered) is not stated; should it be 0, NaN or something else?
