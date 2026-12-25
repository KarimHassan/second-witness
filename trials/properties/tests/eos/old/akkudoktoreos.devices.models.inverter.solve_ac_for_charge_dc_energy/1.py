import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy


def solve(x, y, dc_wh, rated_wh):
    """Call the function with a single curve stored as row 0 of a 2D array."""
    curve_x = np.array([x], dtype=np.float64)
    curve_y = np.array([y], dtype=np.float64)
    return solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, len(x), float(dc_wh), float(rated_wh))


# Piecewise curve used by several tests (load fraction -> efficiency).
X = [0.0, 0.2, 0.5, 1.0]
Y = [0.5, 0.9, 0.96, 0.92]


def test_constant_efficiency():
    # a * 0.9 = 450  ->  a = 450 / 0.9 = 500
    assert solve([0.0, 1.0], [0.9, 0.9], 450.0, 1000.0) == pytest.approx(500.0, rel=1e-9)


def test_ideal_efficiency_returns_dc_energy():
    # a * 1.0 = 730  ->  a = 730
    assert solve([0.0, 1.0], [1.0, 1.0], 730.0, 1000.0) == pytest.approx(730.0, rel=1e-9)


def test_linear_efficiency_solves_quadratic():
    # eff(a/1000) = 0.8 + 0.2 * a/1000
    # a = 500: eff = 0.9, dc = 500 * 0.9 = 450
    assert solve([0.0, 1.0], [0.8, 1.0], 450.0, 1000.0) == pytest.approx(500.0, rel=1e-9)


@pytest.mark.parametrize(
    "dc_wh, expected_ac",
    [
        # a=200: u=0.10, eff=0.5 + (0.10/0.2)*0.4 = 0.70, dc=200*0.70=140
        (140.0, 200.0),
        # a=700: u=0.35, eff=0.9 + (0.15/0.3)*0.06 = 0.93, dc=700*0.93=651
        (651.0, 700.0),
        # a=1500: u=0.75, eff=0.96 - (0.25/0.5)*0.04 = 0.94, dc=1500*0.94=1410
        (1410.0, 1500.0),
    ],
)
def test_each_piece_of_curve(dc_wh, expected_ac):
    assert solve(X, Y, dc_wh, 2000.0) == pytest.approx(expected_ac, rel=1e-9)


@pytest.mark.parametrize("rated_wh", [100.0, 2000.0, 50000.0])
def test_result_scales_with_rated_energy(rated_wh):
    # u=0.35, eff=0.93: a = 0.35*rated, dc = 0.35*rated*0.93
    dc_wh = 0.35 * rated_wh * 0.93
    assert solve(X, Y, dc_wh, rated_wh) == pytest.approx(0.35 * rated_wh, rel=1e-9)


def test_solution_satisfies_defining_equation():
    rated_wh = 2000.0
    for dc_wh in np.linspace(10.0, 1800.0, 60):
        ac = solve(X, Y, dc_wh, rated_wh)
        eff = np.interp(ac / rated_wh, X, Y)
        # a * eff(a / rated) = dc
        assert ac * eff == pytest.approx(dc_wh, rel=1e-9)


def test_smallest_of_two_roots_on_same_piece():
    # For u in [0.5, 1]: eff = 0.9 - (u - 0.5) = 1.4 - u
    # 1000*u*(1.4-u) = 480  ->  u = 0.7 -/+ 0.1  ->  a = 600 or 800
    # First piece gives 480/0.9 = 533.3, outside [0, 500], so smallest is 600
    result = solve([0.0, 0.5, 1.0], [0.9, 0.9, 0.4], 480.0, 1000.0)
    assert result == pytest.approx(600.0, rel=1e-9)


def test_smallest_of_roots_on_different_pieces():
    # First piece: a = 420/0.9 = 466.667 (inside [0, 500])
    # Second piece: u = 0.7 + sqrt(0.07) = 0.9646  ->  a = 964.6 also consistent
    result = solve([0.0, 0.5, 1.0], [0.9, 0.9, 0.4], 420.0, 1000.0)
    assert result == pytest.approx(420.0 / 0.9, rel=1e-9)


def test_zero_dc_energy_needs_zero_ac_energy():
    # a = 0 solves 0 * eff(0) = 0 and is the smallest non-negative value
    assert solve(X, Y, 0.0, 2000.0) == pytest.approx(0.0, abs=1e-9)


def test_inverter_index_and_point_count_select_the_curve():
    # Row 0 uses 2 points (rest is padding); row 1 uses 3 points.
    curve_x = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 1.0]])
    curve_y = np.array([[0.8, 0.8, 0.0], [0.9, 0.9, 0.9]])
    # row 0: a = 360/0.8 = 450
    first = solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, 2, 360.0, 1000.0)
    # row 1: a = 360/0.9 = 400
    second = solve_ac_for_charge_dc_energy(curve_x, curve_y, 1, 3, 360.0, 1000.0)
    assert first == pytest.approx(450.0, rel=1e-9)
    assert second == pytest.approx(400.0, rel=1e-9)


# NOT SETTLED: the layout of curve_x/curve_y and the meaning of inverter and points are not stated (these tests assume 2D arrays, one row per inverter, the first `points` entries valid); is that the intended layout?
# NOT SETTLED: the result when dc_wh cannot be reached within the curve's load range is not stated; should efficiency be held or extrapolated past the end points, or should the result be capped or flagged?
