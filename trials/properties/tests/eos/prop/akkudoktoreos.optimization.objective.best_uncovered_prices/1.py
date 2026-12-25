import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices


def _run(prices, loads, free):
    return np.asarray(
        best_uncovered_prices(
            np.array(prices, dtype=float), np.array(loads, dtype=float), float(free)
        )
    )


def test_returns_one_value_per_slot():
    result = _run([10, 50, 30, 40, 20], [100, 100, 100, 100, 100], 150)
    assert result.shape == (5,)


def test_equal_loads_most_expensive_hours_covered_first():
    result = _run([10, 50, 30, 40, 20], [100, 100, 100, 100, 100], 150)
    expected = [
        40,  # future 50,40,30,20: 150-100=50 left after 50; 40 needs 100 -> 40
        30,  # future 40,30,20: 150-100=50 left after 40; 30 needs 100 -> 30
        20,  # future 40,20: 150-100=50 left after 40; 20 needs 100 -> 20
    ]
    np.testing.assert_allclose(result[:3], expected)


def test_no_stored_energy_gives_highest_future_price():
    result = _run([10, 50, 30, 40, 20], [100, 100, 100, 100, 100], 0)
    expected = [
        50,  # max(50,30,40,20)
        40,  # max(30,40,20)
        40,  # max(40,20)
        20,  # max(20)
    ]
    np.testing.assert_allclose(result[:4], expected)


def test_unequal_loads_small_storage():
    result = _run([1, 5, 9, 7, 3], [10, 200, 50, 300, 80], 100)
    expected = [
        7,  # 100-50 (price 9)=50; price 7 needs 300 -> 7
        7,  # 100-50 (price 9)=50; price 7 needs 300 -> 7
        7,  # future 7,3: price 7 needs 300 > 100 -> 7
    ]
    np.testing.assert_allclose(result[:3], expected)


def test_unequal_loads_large_storage():
    result = _run([1, 5, 9, 7, 3], [10, 200, 50, 300, 80], 400)
    expected = [
        5,  # 400-50-300=50 left; price 5 needs 200 -> 5
        3,  # future 9,7,3: 400-50-300=50 left; price 3 needs 80 -> 3
    ]
    np.testing.assert_allclose(result[:2], expected)


def test_exactly_covered_hour_counts_as_covered():
    result = _run([1, 30, 20, 10], [100, 100, 100, 100], 100)
    # slot 0: price 30 needs 100 of 100 (fully covered); price 20 gets 0 -> 20
    assert result[0] == pytest.approx(20)


def test_partially_covered_hour_defines_price():
    result = _run([1, 30, 20, 10], [100, 100, 100, 100], 99)
    # slot 0: price 30 needs 100 > 99, not fully covered -> 30
    assert result[0] == pytest.approx(30)


def test_current_and_past_slots_are_not_future():
    result = _run([100, 90, 5, 8, 6], [100, 100, 100, 100, 100], 0)
    expected_slot_2 = 8  # future of slot 2 is 8,6 -> 8; 100, 90 are past, 5 is current
    assert result[2] == pytest.approx(expected_slot_2)


def test_current_load_does_not_use_stored_energy():
    result = _run([50, 40, 30], [1000, 100, 100], 150)
    # slot 0: 150-100 (price 40)=50; price 30 needs 100 -> 30
    assert result[0] == pytest.approx(30)


def test_more_stored_energy_never_raises_price():
    prices = [12, 31, 7, 25, 18, 40, 9]
    loads = [200, 150, 300, 100, 250, 120, 180]
    # Slot 0 future load = 150+300+100+250+120+180 = 1100, so all values below leave a remainder
    values = [_run(prices, loads, free)[0] for free in (0, 130, 300, 500, 800, 1000)]
    expected = [
        40,  # nothing covered
        31,  # 130-120=10; 31 needs 150
        25,  # 300-120-150=30; 25 needs 100
        18,  # 500-370=130; 18 needs 250
        9,   # 800-620=180; 9 needs 180 is exactly covered at 800, leaving 7
        7,   # 1000-800=200; 7 needs 300
    ]
    expected[4] = 9 if 800 - 620 < 180 else 7  # 800-620=180 covers price 9 fully -> 7
    np.testing.assert_allclose(values, expected)


# NOT SETTLED: the value when stored energy covers every future load (or no future slot exists), should it be 0, NaN, -inf or something else?
