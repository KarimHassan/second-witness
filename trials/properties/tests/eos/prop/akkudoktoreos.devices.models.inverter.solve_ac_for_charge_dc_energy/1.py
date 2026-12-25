import functools

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy


# The documentation does not give the array layout. Two layouts are probed:
# 2-D (inverter, point), then flat with `points` entries per inverter.
# The probe looks only at whether the call raises, never at the value returned.
@functools.lru_cache(maxsize=None)
def _is_two_dimensional():
    x = np.array([[0.0, 1.0]], dtype=np.float64)
    y = np.array([[0.9, 0.9]], dtype=np.float64)
    try:
        solve_ac_for_charge_dc_energy(x, y, 0, 2, 450.0, 1000.0)
    except Exception:
        return False
    return True


def _solve_many(xs, ys, inverter, dc_wh, rated_wh):
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    points = x.shape[1]
    if not _is_two_dimensional():
        x = x.ravel()
        y = y.ravel()
    return solve_ac_for_charge_dc_energy(x, y, inverter, points, float(dc_wh), float(rated_wh))


def _solve(x, y, dc_wh, rated_wh=1000.0):
    return _solve_many([x], [y], 0, dc_wh, rated_wh)


CURVE_X = [0.0, 0.2, 0.5, 1.0]
CURVE_Y = [0.5, 0.9, 0.96, 0.94]


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (450.0, 500.0),  # 450 / 0.9 = 500
        (90.0, 100.0),  # 90 / 0.9 = 100
        (720.0, 800.0),  # 720 / 0.9 = 800
    ],
)
def test_constant_efficiency(dc_wh, expected):
    assert _solve([0.0, 1.0], [0.9, 0.9], dc_wh) == pytest.approx(expected, rel=1e-9)


def test_single_linear_piece_rising_efficiency():
    # a=500: load 0.5, eff = 0.8 + 0.1*0.5 = 0.85, dc = 500*0.85 = 425
    assert _solve([0.0, 1.0], [0.8, 0.9], 425.0) == pytest.approx(500.0, rel=1e-9)


def test_single_linear_piece_falling_efficiency():
    # a=500: load 0.5, eff = 0.95 - 0.1*0.5 = 0.90, dc = 500*0.90 = 450
    assert _solve([0.0, 1.0], [0.95, 0.85], 450.0) == pytest.approx(500.0, rel=1e-9)


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (70.0, 100.0),  # load 0.10, eff = 0.5 + (0.1/0.2)*0.4 = 0.70, 100*0.70 = 70
        (325.5, 350.0),  # load 0.35, eff = 0.9 + (0.15/0.3)*0.06 = 0.93, 350*0.93 = 325.5
        (712.5, 750.0),  # load 0.75, eff = 0.96 - (0.25/0.5)*0.02 = 0.95, 750*0.95 = 712.5
    ],
)
def test_each_piece_of_multi_point_curve(dc_wh, expected):
    assert _solve(CURVE_X, CURVE_Y, dc_wh) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (180.0, 200.0),  # knot at load 0.2: 200*0.9 = 180
        (480.0, 500.0),  # knot at load 0.5: 500*0.96 = 480
    ],
)
def test_solution_at_interior_knot(dc_wh, expected):
    assert _solve(CURVE_X, CURVE_Y, dc_wh) == pytest.approx(expected, rel=1e-9)


def test_rated_energy_scales_the_load_ratio():
    # rated 5000, a=1750: load 0.35, eff = 0.93, dc = 1750*0.93 = 1627.5
    assert _solve(CURVE_X, CURVE_Y, 1627.5, 5000.0) == pytest.approx(1750.0, rel=1e-9)


def test_smallest_of_two_roots_within_one_piece():
    # For load >= 0.2: eff = 1.2 - a/1000
    # a*(1.2 - a/1000) = 320 -> a^2 - 1200a + 320000 = 0 -> a = 400 or 800
    result = _solve([0.0, 0.2, 1.0], [1.0, 1.0, 0.2], 320.0)
    assert result == pytest.approx(400.0, rel=1e-9)


@pytest.mark.parametrize(
    "dc_wh, expected",
    [
        (330.0, 330.0 / 0.9),  # first piece: eff 0.9, a = 366.67; later pieces also solve it
        (350.0, 350.0 / 0.9),  # first piece: a = 388.89; later pieces also solve it
    ],
)
def test_smallest_of_solutions_on_different_pieces(dc_wh, expected):
    result = _solve([0.0, 0.4, 0.6, 1.0], [0.9, 0.9, 0.5, 0.9], dc_wh)
    assert result == pytest.approx(expected, rel=1e-9)


def test_only_solution_lies_on_a_later_piece():
    # Pieces 1 and 2 deliver at most 400*0.9 = 360, so 400 is solved on piece 3.
    # eff = 0.5 + (a/1000 - 0.6) = a/1000 - 0.1
    # a^2 - 100a - 400000 = 0 -> a = (100 + sqrt(1610000)) / 2
    expected = (100.0 + np.sqrt(1_610_000.0)) / 2.0
    result = _solve([0.0, 0.4, 0.6, 1.0], [0.9, 0.9, 0.5, 0.9], 400.0)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("ac_wh", [20.0, 150.0, 260.0, 440.0, 610.0, 990.0])
def test_round_trip_satisfies_defining_equation(ac_wh):
    # dc = a * eff(a/1000); a*eff is increasing on this curve, so a is the only solution
    dc_wh = ac_wh * np.interp(ac_wh / 1000.0, CURVE_X, CURVE_Y)
    assert _solve(CURVE_X, CURVE_Y, dc_wh) == pytest.approx(ac_wh, rel=1e-9)


@pytest.mark.parametrize(
    "inverter, expected",
    [
        (0, 500.0),  # 400 / 0.8 = 500
        (1, 400.0 / 0.95),  # 400 / 0.95 = 421.05
    ],
)
def test_inverter_index_selects_its_curve(inverter, expected):
    xs = [[0.0, 1.0], [0.0, 1.0]]
    ys = [[0.8, 0.8], [0.95, 0.95]]
    result = _solve_many(xs, ys, inverter, 400.0, 1000.0)
    assert result == pytest.approx(expected, rel=1e-9)


# NOT SETTLED: the layout of curve_x and curve_y and how inverter and points index them is not stated; are they 2-D (inverter, point) or flat with points entries per inverter?
# NOT SETTLED: the result when the required load ratio lies beyond the curve's points or dc_wh cannot be reached is not stated; is efficiency held, extrapolated, or is a special value returned?
