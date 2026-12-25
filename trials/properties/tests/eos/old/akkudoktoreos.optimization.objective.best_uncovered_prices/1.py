import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices


def _call(prices, loads, free_ac_wh):
    return best_uncovered_prices(
        np.array(prices, dtype=float), np.array(loads, dtype=float), float(free_ac_wh)
    )


def test_returns_one_value_per_slot():
    result = _call([10, 50, 20, 40, 30], [100, 100, 100, 100, 100], 0)

    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)


def test_empty_battery_gives_highest_future_price():
    result = _call([10, 50, 20, 40, 30], [100, 100, 100, 100, 100], 0)

    # slot 0: max(50, 20, 40, 30) = 50
    # slot 1: max(20, 40, 30) = 40
    # slot 2: max(40, 30) = 40
    # slot 3: max(30) = 30
    np.testing.assert_allclose(result[:4], [50, 40, 40, 30])


def test_current_slot_is_not_a_future_price():
    result = _call([90, 20, 30], [100, 100, 100], 0)

    # slot 0: max(20, 30) = 30, its own price 90 is not in the future
    # slot 1: max(30) = 30
    np.testing.assert_allclose(result[:2], [30, 30])


def test_past_prices_are_ignored():
    result = _call([100, 90, 10, 20, 15], [100, 100, 100, 100, 100], 0)

    # slot 2: max(20, 15) = 20
    # slot 3: max(15) = 15
    np.testing.assert_allclose(result[2:4], [20, 15])


def test_stored_energy_covers_most_expensive_hours_first():
    result = _call([10, 50, 20, 40, 30], [100, 100, 100, 100, 100], 150)

    # slot 0: 50 -> cum 100 <= 150, 40 -> cum 200 > 150, so 40
    # slot 1: 40 -> cum 100 <= 150, 30 -> cum 200 > 150, so 30
    # slot 2: 40 -> cum 100 <= 150, 30 -> cum 200 > 150, so 30
    np.testing.assert_allclose(result[:3], [40, 30, 30])


def test_exactly_covered_hour_counts_as_fully_covered():
    result = _call([10, 50, 20, 40, 30], [100, 100, 100, 100, 100], 100)

    # slot 0: 50 -> cum 100 = 100 (covered), 40 -> cum 200 > 100, so 40
    # slot 1: 40 -> cum 100 (covered), 30 -> cum 200 > 100, so 30
    # slot 2: 40 -> cum 100 (covered), 30 -> cum 200 > 100, so 30
    np.testing.assert_allclose(result[:3], [40, 30, 30])


def test_partially_covered_hour_defines_the_price():
    result = _call([10, 50, 40, 30], [100, 100, 100, 100], 99)

    # slot 0: 50 -> cum 100 > 99, not fully covered, so 50
    # slot 1: 40 -> cum 100 > 99, so 40
    # slot 2: 30 -> cum 100 > 99, so 30
    np.testing.assert_allclose(result[:3], [50, 40, 30])


def test_unequal_loads_small_battery():
    result = _call([5, 30, 10, 20], [999, 50, 400, 200], 100)

    # slot 0: 30 -> cum 50 <= 100, 20 -> cum 50 + 200 = 250 > 100, so 20
    # slot 1: 20 -> cum 200 > 100, so 20
    # slot 2: 20 -> cum 200 > 100, so 20
    np.testing.assert_allclose(result[:3], [20, 20, 20])


def test_unequal_loads_larger_battery():
    result = _call([5, 30, 10, 20], [999, 50, 400, 200], 260)

    # slot 0: 30 -> cum 50, 20 -> cum 250 <= 260, 10 -> cum 650 > 260, so 10
    # slot 1: 20 -> cum 200 <= 260, 10 -> cum 600 > 260, so 10
    np.testing.assert_allclose(result[:2], [10, 10])


def test_tied_prices():
    result = _call([1, 40, 40, 20], [100, 100, 100, 100], 150)

    # slot 0: 40 -> cum 100 <= 150, 40 -> cum 200 > 150, so 40
    # slot 1: 40 -> cum 100 <= 150, 20 -> cum 200 > 150, so 20
    np.testing.assert_allclose(result[:2], [40, 20])


def test_fractional_prices():
    result = _call([0.10, 0.35, 0.22, 0.28], [500, 500, 500, 500], 600)

    # slot 0: 0.35 -> cum 500 <= 600, 0.28 -> cum 1000 > 600, so 0.28
    # slot 1: 0.28 -> cum 500 <= 600, 0.22 -> cum 1000 > 600, so 0.22
    np.testing.assert_allclose(result[:2], [0.28, 0.22])


@pytest.mark.parametrize("seed", range(20))
def test_matches_documented_rule_on_random_inputs(seed):
    rng = np.random.default_rng(seed)
    n = 24
    prices = rng.permutation(np.arange(1, n + 1)).astype(float)
    loads = rng.integers(1, 500, size=n).astype(float)
    free = float(rng.integers(0, 2000))

    result = best_uncovered_prices(prices, loads, free)

    assert result.shape == (n,)
    for i in range(n):
        used = 0.0
        # Walk the future hours from most to least expensive; the first one whose
        # cumulative load exceeds the stored energy gives the expected price.
        for j in sorted(range(i + 1, n), key=lambda k: -prices[k]):
            used += loads[j]
            if used > free:
                assert result[i] == pytest.approx(prices[j]), f"slot {i}"
                break


# NOT SETTLED: the value for a slot whose future load is entirely covered by the stored energy is not stated; should it be 0, NaN, the lowest future price or something else?
