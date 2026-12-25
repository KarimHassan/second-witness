import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices

# In every checked slot, the expected value is the same whether or not
# "future" includes the current slot. Some hour also always remains uncovered.


def _run(prices, loads, free_ac_wh):
    return best_uncovered_prices(
        np.array(prices, dtype=float), np.array(loads, dtype=float), free_ac_wh
    )


def test_returns_one_value_per_slot():
    result = _run([0.1, 0.2, 0.3, 0.4], [100, 100, 100, 100], 50.0)
    assert np.shape(result) == (4,)


@pytest.mark.parametrize(
    "free_ac_wh, expected",
    [
        (50.0, 0.5),  # 50 < 300, so the 0.5 hour is not fully covered
        (200.0, 0.5),  # 200 < 300, so the 0.5 hour is still not fully covered
        (350.0, 0.4),  # 350 - 300 = 50 < 100, so 0.4 is not fully covered
        (450.0, 0.3),  # 450 - 300 - 100 = 50 < 100, so 0.3 is not fully covered
    ],
)
def test_energy_is_consumed_by_most_expensive_hours_first(free_ac_wh, expected):
    result = _run([0.0, 0.5, 0.4, 0.3], [0, 300, 100, 100], free_ac_wh)
    assert result[0] == pytest.approx(expected)


def test_price_order_matters_rather_than_time_order():
    # Descending prices: 0.5, 0.4, 0.3, 0.2
    # 150 - 100 (0.5) = 50 < 100, so the answer is 0.4
    result = _run([0.0, 0.2, 0.5, 0.3, 0.4], [0, 100, 100, 100, 100], 150.0)
    assert result[0] == pytest.approx(0.4)


def test_cheap_hour_first_in_time_does_not_consume_energy_first():
    # 150 - 100 (0.9) = 50 < 100 (0.6), so the answer is 0.6
    result = _run([0.0, 0.1, 0.6, 0.9], [0, 100, 100, 100], 150.0)
    assert result[0] == pytest.approx(0.6)


def test_each_slot_applies_the_full_stored_energy_to_its_own_future():
    result = _run([0.1, 0.2, 0.3, 0.4], [100, 100, 100, 100], 150.0)
    # slot 0: 150 - 100 (0.4) = 50 < 100, so 0.3
    # slot 1: 150 - 100 (0.4) = 50 < 100, so 0.3
    np.testing.assert_allclose(result[:2], [0.3, 0.3])


def test_small_stored_energy_leaves_highest_future_price_uncovered():
    result = _run([0.1, 0.2, 0.3, 0.4], [100, 100, 100, 100], 50.0)
    # slots 0 to 2: 50 < 100 in the 0.4 hour, so 0.4
    np.testing.assert_allclose(result[:3], [0.4, 0.4, 0.4])


def test_past_prices_are_ignored():
    result = _run([0.9, 0.1, 0.2, 0.3], [100, 100, 100, 100], 50.0)
    # slots 1 and 2: the 0.9 hour is past; 50 < 100 in the 0.3 hour, so 0.3
    np.testing.assert_allclose(result[1:3], [0.3, 0.3])


def test_expensive_hour_without_load_is_not_reported_as_uncovered():
    # The 0.9 hour needs 0 Wh, so it is covered.
    # 50 < 100 in the 0.5 hour, so the answer is 0.5
    result = _run([0.0, 0.9, 0.5, 0.3], [0, 0, 100, 100], 50.0)
    assert result[0] == pytest.approx(0.5)


def test_no_stored_energy_gives_highest_future_price_with_load():
    result = _run([0.0, 0.3, 0.7, 0.5], [0, 100, 100, 100], 0.0)
    # nothing is covered, so the highest future price is 0.7
    assert result[0] == pytest.approx(0.7)


# NOT SETTLED: the result when the stored energy covers every future load (including the last slot), where no uncovered price exists: should it be 0, NaN, or another value?
# NOT SETTLED: whether "future" includes the current slot: should slot t consider its own price and load, or only slots after t?
