import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices

# Slot i looks at the slots after it ("future"). Stored energy is assigned to them
# from the most expensive downwards. The result is the price of the first one that
# is not fully covered. Slots with no uncovered future hour are not asserted,
# because the documentation gives no value for them.

PRICES = np.array([10.0, 50.0, 30.0, 40.0, 20.0])
LOADS = np.array([100.0, 100.0, 100.0, 100.0, 100.0])


def test_returns_one_value_per_slot():
    result = best_uncovered_prices(PRICES, LOADS, 150.0)
    assert np.asarray(result).shape == (5,)  # 5 prices -> 5 slots


def test_little_stored_energy_leaves_most_expensive_future_hour_uncovered():
    result = best_uncovered_prices(PRICES, LOADS, 50.0)
    # slot 0: future 50,40,30,20; 50 Wh < 100 Wh, so 50 is uncovered
    # slot 1: future 40,30,20 -> 40
    # slot 2: future 40,20 -> 40
    # slot 3: future 20 -> 20
    np.testing.assert_allclose(result[:4], [50.0, 40.0, 40.0, 20.0])


def test_partly_covered_hour_defines_price():
    result = best_uncovered_prices(PRICES, LOADS, 150.0)
    # slot 0: 50 takes 100, 50 Wh left for 40 (needs 100) -> 40
    # slot 1: 40 takes 100, 50 Wh left for 30 -> 30
    # slot 2: 40 takes 100, 50 Wh left for 20 -> 20
    np.testing.assert_allclose(result[:3], [40.0, 30.0, 20.0])


def test_exactly_covered_hour_is_skipped():
    result = best_uncovered_prices(PRICES, LOADS, 200.0)
    # slot 0: 50 and 40 fully covered (200 Wh), next is 30
    # slot 1: 40 and 30 fully covered, next is 20
    np.testing.assert_allclose(result[:2], [30.0, 20.0])


def test_unequal_loads_are_accumulated_in_price_order():
    prices = np.array([5.0, 20.0, 40.0, 30.0, 10.0])
    loads = np.array([999.0, 500.0, 100.0, 300.0, 50.0])
    result = best_uncovered_prices(prices, loads, 450.0)
    # slot 0: 40 takes 100 (350 left), 30 takes 300 (50 left), 20 needs 500 -> 20
    # slot 1: 40 takes 100, 30 takes 300 (50 left), 10 needs 50: all covered, not asserted
    assert result[0] == pytest.approx(20.0)


def test_current_and_past_slots_do_not_count():
    prices = np.array([100.0, 90.0, 10.0, 20.0])
    loads = np.array([100.0, 100.0, 100.0, 100.0])
    result = best_uncovered_prices(prices, loads, 50.0)
    # slot 0: future 90,10,20 -> 90 (own price 100 is not future)
    # slot 1: future 10,20 -> 20
    # slot 2: future 20 -> 20
    np.testing.assert_allclose(result[:3], [90.0, 20.0, 20.0])


def test_equal_prices_give_that_price():
    prices = np.full(4, 25.0)
    loads = np.full(4, 100.0)
    result = best_uncovered_prices(prices, loads, 50.0)
    # every future hour costs 25 and 50 Wh cannot cover a 100 Wh hour
    np.testing.assert_allclose(result[:3], [25.0, 25.0, 25.0])


@pytest.mark.parametrize("seed", range(20))
def test_matches_documented_rule_on_random_inputs(seed):
    rng = np.random.default_rng(seed)
    prices = rng.permutation(np.arange(1, 25)).astype(float)
    loads = rng.integers(1, 500, size=24).astype(float)
    free = float(rng.integers(1, 2000)) + 0.5  # never exactly on a load boundary

    result = best_uncovered_prices(prices, loads, free)

    for i in range(23):
        used = 0.0
        # most expensive future hour first
        for j in sorted(range(i + 1, 24), key=lambda k: -prices[k]):
            used += loads[j]  # energy needed to cover everything down to price j
            if used > free:  # first hour not fully covered
                assert result[i] == pytest.approx(prices[j]), f"slot {i}"
                break


# NOT SETTLED: the value when stored energy covers every future hour, or no future hour exists (last slot), is not given; should it be 0, NaN, -inf or something else?
