import math

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy


def _solve(x, y, dc_wh, rated_wh):
    # Layout assumed: one row per inverter, `points` valid entries in each row.
    curve_x = np.array([x], dtype=np.float64)
    curve_y = np.array([y], dtype=np.float64)
    return solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, len(x), float(dc_wh), float(rated_wh))


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (90.0, 100.0),  # 90 / 0.9 = 100
        (450.0, 500.0),  # 450 / 0.9 = 500
        (810.0, 900.0),  # 810 / 0.9 = 900
    ],
)
def test_constant_efficiency(dc_wh, expected):
    assert _solve([0.0, 1.0], [0.9, 0.9], dc_wh, 1000.0) == pytest.approx(expected, rel=1e-9)


def test_lossless_conversion_draws_the_dc_energy():
    # a * 1.0 = 300 -> a = 300
    assert _solve([0.0, 1.0], [1.0, 1.0], 300.0, 1000.0) == pytest.approx(300.0, rel=1e-9)


def test_rising_linear_efficiency():
    # eff(f) = 0.8 + 0.1 f; at a = 500: f = 0.5, eff = 0.85, 500 * 0.85 = 425
    assert _solve([0.0, 1.0], [0.8, 0.9], 425.0, 1000.0) == pytest.approx(500.0, rel=1e-9)


def test_falling_linear_efficiency():
    # eff(f) = 0.95 - 0.1 f; at a = 500: eff = 0.90, 500 * 0.90 = 450
    assert _solve([0.0, 1.0], [0.95, 0.85], 450.0, 1000.0) == pytest.approx(500.0, rel=1e-9)


def test_solution_on_first_piece():
    # eff(f) = 0.5 + 2 f on [0, 0.2]; a = 100: eff = 0.7, 100 * 0.7 = 70
    result = _solve([0.0, 0.2, 1.0], [0.5, 0.9, 0.95], 70.0, 1000.0)
    assert result == pytest.approx(100.0, rel=1e-9)


def test_solution_on_second_piece():
    # eff(f) = 0.9 + 0.0625 (f - 0.2); a = 600: eff = 0.925, 600 * 0.925 = 555
    result = _solve([0.0, 0.2, 1.0], [0.5, 0.9, 0.95], 555.0, 1000.0)
    assert result == pytest.approx(600.0, rel=1e-9)


def test_solution_at_breakpoint():
    # a = 200: eff = 0.9, 200 * 0.9 = 180
    result = _solve([0.0, 0.2, 1.0], [0.5, 0.9, 0.95], 180.0, 1000.0)
    assert result == pytest.approx(200.0, rel=1e-9)


def test_load_fraction_is_relative_to_rated_energy():
    # rated 4000, a = 2000: f = 0.5, eff = 0.85, 2000 * 0.85 = 1700
    assert _solve([0.0, 1.0], [0.8, 0.9], 1700.0, 4000.0) == pytest.approx(2000.0, rel=1e-9)


def test_smallest_of_two_roots_on_same_piece():
    # For f in [0.5, 1]: eff = 1.6 - 1.2 f, so 1000 f (1.6 - 1.2 f) = 520
    # 1.2 f^2 - 1.6 f + 0.52 = 0 -> f = (1.6 -/+ sqrt(2.56 - 2.496)) / 2.4
    # smallest a = 1000 * (1.6 - sqrt(0.064)) / 2.4 = 561.257...
    expected = 1000.0 * (1.6 - math.sqrt(0.064)) / 2.4
    result = _solve([0.0, 0.5, 1.0], [1.0, 1.0, 0.4], 520.0, 1000.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_smallest_of_roots_on_different_pieces():
    # First piece: eff = 1 -> a = 450
    # Second piece: 1.2 f^2 - 1.6 f + 0.45 = 0 also gives a = 930.19..., which is larger
    result = _solve([0.0, 0.5, 1.0], [1.0, 1.0, 0.4], 450.0, 1000.0)
    assert result == pytest.approx(450.0, rel=1e-9)


@pytest.mark.parametrize("ac_wh", [25.0, 75.0, 150.0, 350.0, 650.0, 990.0])
def test_round_trip_on_monotonic_curve(ac_wh):
    x = [0.0, 0.1, 0.3, 0.6, 1.0]
    y = [0.6, 0.85, 0.93, 0.96, 0.94]
    # dc = a * interpolated efficiency at a / 1000
    dc_wh = ac_wh * float(np.interp(ac_wh / 1000.0, x, y))
    assert _solve(x, y, dc_wh, 1000.0) == pytest.approx(ac_wh, rel=1e-9)


def test_selected_inverter_curve_is_used():
    curve_x = np.array([[0.0, 1.0], [0.0, 1.0]])
    curve_y = np.array([[0.5, 0.5], [0.8, 0.8]])
    # inverter 0: 200 / 0.5 = 400
    first = solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, 2, 200.0, 1000.0)
    # inverter 1: 200 / 0.8 = 250
    second = solve_ac_for_charge_dc_energy(curve_x, curve_y, 1, 2, 200.0, 1000.0)
    assert first == pytest.approx(400.0, rel=1e-9)
    assert second == pytest.approx(250.0, rel=1e-9)


def test_entries_beyond_points_are_ignored():
    curve_x = np.array([[0.0, 1.0, 0.0, 0.0]])
    curve_y = np.array([[0.9, 0.9, 0.1, 0.1]])
    # only the first 2 points count: 450 / 0.9 = 500
    result = solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, 2, 450.0, 1000.0)
    assert result == pytest.approx(500.0, rel=1e-9)


# NOT SETTLED: the layout of curve_x and curve_y is not stated (these tests assume shape (inverters, samples) with `points` valid samples per row); what shape and indexing are intended?
# NOT SETTLED: the result is not defined when no point on the curve delivers dc_wh (for example, more than the rated load can supply); should the function extrapolate, hold the end efficiency, cap the value or signal an error?
