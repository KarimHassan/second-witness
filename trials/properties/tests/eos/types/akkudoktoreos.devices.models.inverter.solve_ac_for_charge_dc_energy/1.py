import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy

# Assumed layout: curve_x and curve_y have shape (number of inverters, number of points),
# `inverter` selects the row and `points` is the number of points in that row.
# curve_x is the AC load fraction a / rated_wh, curve_y is the efficiency as a fraction,
# and efficiency is linear between points (which makes each piece a quadratic in a).


def solve(x, y, dc_wh, rated_wh, inverter=0):
    curve_x = np.atleast_2d(np.array(x, dtype=np.float64))
    curve_y = np.atleast_2d(np.array(y, dtype=np.float64))
    return solve_ac_for_charge_dc_energy(
        curve_x, curve_y, inverter, curve_x.shape[1], float(dc_wh), float(rated_wh)
    )


def test_constant_efficiency():
    result = solve([0.0, 1.0], [0.8, 0.8], 400.0, 1000.0)
    assert result == pytest.approx(500.0)  # 400 / 0.8


def test_rising_linear_efficiency():
    result = solve([0.0, 1.0], [0.8, 1.0], 450.0, 1000.0)
    # a * (0.8 + 0.2 * a / 1000) = 450; a = 500 gives 500 * 0.9 = 450
    assert result == pytest.approx(500.0)


def test_falling_linear_efficiency_returns_smaller_root():
    result = solve([0.0, 1.0], [1.0, 0.8], 450.0, 1000.0)
    # a * (1 - 0.2 * a / 1000) = 450 has roots 500 and 4500
    assert result == pytest.approx(500.0)


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (220.0, 250.0),  # eff(0.25) = 0.88; 250 * 0.88 = 220
        (480.0, 500.0),  # eff(0.50) = 0.96; 500 * 0.96 = 480
        (705.0, 750.0),  # eff(0.75) = 0.94; 750 * 0.94 = 705
        (920.0, 1000.0),  # eff(1.00) = 0.92; 1000 * 0.92 = 920
    ],
)
def test_multi_piece_curve(dc_wh, expected):
    result = solve([0.0, 0.5, 1.0], [0.8, 0.96, 0.92], dc_wh, 1000.0)
    assert result == pytest.approx(expected)


def test_load_fraction_uses_rated_energy():
    result = solve([0.0, 0.5, 1.0], [0.8, 0.96, 0.92], 1100.0, 5000.0)
    # a = 1250, a / 5000 = 0.25, eff = 0.88; 1250 * 0.88 = 1100
    assert result == pytest.approx(1250.0)


def test_smallest_of_several_consistent_values():
    x = [0.0, 0.2, 0.5, 0.6, 1.0]
    y = [0.9, 0.9, 0.9, 0.5, 0.9]
    result = solve(x, y, 360.0, 1000.0)
    # flat piece: 360 / 0.9 = 400
    # later pieces also reach 360, near a = 566 and a = 652, but these are larger
    assert result == pytest.approx(400.0)


def test_solution_only_on_last_piece_of_dipping_curve():
    x = [0.0, 0.2, 0.5, 0.6, 1.0]
    y = [0.9, 0.9, 0.9, 0.5, 0.9]
    result = solve(x, y, 680.0, 1000.0)
    # a * eff is at most 450 up to a = 600, so the solution is on the last piece
    # eff(0.85) = 0.5 + 0.25 = 0.75 gives 637.5, so solve f * (f - 0.1) = 0.68
    # f = (0.1 + sqrt(0.01 + 2.72)) / 2
    expected = 1000.0 * (0.1 + np.sqrt(2.73)) / 2.0
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("dc_wh", [10.0, 123.4, 333.3, 599.9, 850.0])
def test_result_satisfies_defining_equation(dc_wh):
    x = [0.0, 0.1, 0.3, 0.7, 1.0]
    y = [0.6, 0.85, 0.93, 0.95, 0.9]
    result = solve(x, y, dc_wh, 1000.0)
    # a * efficiency(a / rated) must equal dc_wh
    assert result * np.interp(result / 1000.0, x, y) == pytest.approx(dc_wh)


def test_inverter_index_selects_curve():
    x = [[0.0, 1.0], [0.0, 1.0]]
    y = [[0.5, 0.5], [0.8, 0.8]]
    assert solve(x, y, 400.0, 1000.0, inverter=0) == pytest.approx(800.0)  # 400 / 0.5
    assert solve(x, y, 400.0, 1000.0, inverter=1) == pytest.approx(500.0)  # 400 / 0.8


# NOT SETTLED: the layout of curve_x and curve_y and the meaning of inverter and points are not documented; are the arrays (inverter, point) rows with points as the valid count in each row?
# NOT SETTLED: efficiency outside the curve's end points and the result for an unreachable dc_wh are not defined; should the end efficiency be held or extrapolated, and what is returned when no value is consistent?
