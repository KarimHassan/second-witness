import numpy as np
import pytest

from akkudoktoreos.optimization.objective import best_uncovered_prices


def _run(prices, loads, free_ac_wh):
    return best_uncovered_prices(
        np.array(prices, dtype=float), np.array(loads, dtype=float), float(free_ac_wh)
    )


def test_returns_one_value_per_slot():
    result = _run([0.10, 0.20, 0.30, 0.40], [100, 100, 100, 100], 50)
    assert result.shape == (4,)


@pytest.mark.parametrize(
    "free_ac_wh, expected",
    [
        # Future slots by price: 0.40 (cum 100), 0.30 (cum 200), 0.20 (cum 300)
        (0, 0.40),  # nothing covered, so the dearest hour is uncovered
        (50, 0.40),  # 50 < 100, so 0.40 is only partly covered
        (150, 0.30),  # 100 <= 150 < 200, so 0.30 is only partly covered
        (250, 0.20),  # 200 <= 250 < 300, so 0.20 is only partly covered
    ],
)
def test_stored_energy_covers_most_expensive_hours_first(free_ac_wh, expected):
    result = _run([0.01, 0.40, 0.20, 0.30], [100, 100, 100, 100], free_ac_wh)
    assert result[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "free_ac_wh, expected",
    [
        # Future slots by price: 0.50 (cum 200), 0.30 (cum 500), 0.20 (cum 1500)
        (100, 0.50),  # 100 < 200
        (400, 0.30),  # 200 <= 400 < 500
        (600, 0.20),  # 500 <= 600 < 1500
    ],
)
def test_coverage_uses_the_load_of_each_hour(free_ac_wh, expected):
    result = _run([0.01, 0.20, 0.50, 0.30], [10, 1000, 200, 300], free_ac_wh)
    assert result[0] == pytest.approx(expected)


def test_past_prices_are_ignored():
    result = _run([0.90, 0.01, 0.20, 0.30], [100, 100, 100, 100], 50)
    # From slot 1 the dearest future hour is 0.30 (load 100 > 50); 0.90 is in the past
    assert result[1] == pytest.approx(0.30)


def test_each_slot_is_evaluated_with_the_stored_energy():
    result = _run([0.10, 0.20, 0.30, 0.40], [100, 100, 100, 100], 150)
    # Slot 0: 0.40 takes 100, 0.30 gets only 50 of 100, so 0.30
    # Slot 1: the same two future hours, so 0.30
    np.testing.assert_allclose(result[:2], [0.30, 0.30])


def test_result_changes_as_expensive_hours_move_into_the_past():
    result = _run([0.01, 0.80, 0.02, 0.50, 0.40], [10, 100, 10, 100, 100], 50)
    # Slot 0: dearest future hour 0.80 (load 100 > 50)
    # Slot 2: 0.80 has passed; dearest future hour is 0.50 (load 100 > 50)
    assert result[0] == pytest.approx(0.80)
    assert result[2] == pytest.approx(0.50)


def test_negative_prices():
    result = _run([-0.50, -0.10, -0.30, -0.20], [100, 100, 100, 100], 150)
    # Future by price: -0.10 (cum 100), -0.20 (cum 200 > 150), so -0.20
    assert result[0] == pytest.approx(-0.20)


# NOT SETTLED: whether "future" includes the current slot; does the value for slot i consider slot i's own price and load, or only slots after i?
# NOT SETTLED: the value when stored energy covers all future load (or no future slot exists); should it be 0, NaN, the lowest future price or something else?
