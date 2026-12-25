import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy


def _solve(x, y, dc_wh, rated_wh):
    # One inverter (row 0), with every point of its curve in use.
    curve_x = np.array([x], dtype=np.float64)
    curve_y = np.array([y], dtype=np.float64)
    return solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, len(x), float(dc_wh), float(rated_wh))


CURVE_X = [0.0, 0.1, 0.5, 1.0]
CURVE_Y = [0.5, 0.9, 0.96, 0.94]


def test_lossless_conversion_draws_exactly_dc_energy():
    # a * 1.0 = 1234 -> a = 1234
    assert _solve([0.0, 1.0], [1.0, 1.0], 1234.0, 5000.0) == pytest.approx(1234.0)


def test_constant_efficiency():
    # a * 0.9 = 900 -> a = 1000
    assert _solve([0.0, 0.5, 1.0], [0.9, 0.9, 0.9], 900.0, 5000.0) == pytest.approx(1000.0)


def test_single_linear_piece_solves_quadratic():
    # a = 500: load 0.5, eff = 0.8 + 0.2 * 0.5 = 0.9, dc = 500 * 0.9 = 450
    assert _solve([0.0, 1.0], [0.8, 1.0], 450.0, 1000.0) == pytest.approx(500.0)


@pytest.mark.parametrize(
    "dc_wh, expected_ac",
    [
        # load 0.05: eff = 0.5 + 0.4 * 0.05 / 0.1 = 0.7; 500 * 0.7 = 350
        (350.0, 500.0),
        # load 0.3: eff = 0.9 + 0.06 * 0.2 / 0.4 = 0.93; 3000 * 0.93 = 2790
        (2790.0, 3000.0),
        # load 0.8: eff = 0.96 - 0.02 * 0.3 / 0.5 = 0.948; 8000 * 0.948 = 7584
        (7584.0, 8000.0),
    ],
)
def test_solution_inside_each_piece(dc_wh, expected_ac):
    assert _solve(CURVE_X, CURVE_Y, dc_wh, 10000.0) == pytest.approx(expected_ac)


@pytest.mark.parametrize(
    "dc_wh, expected_ac",
    [
        # load 0.1: 1000 * 0.9 = 900
        (900.0, 1000.0),
        # load 0.5: 5000 * 0.96 = 4800
        (4800.0, 5000.0),
    ],
)
def test_solution_at_interior_curve_points(dc_wh, expected_ac):
    assert _solve(CURVE_X, CURVE_Y, dc_wh, 10000.0) == pytest.approx(expected_ac)


def test_smallest_root_within_one_piece():
    # eff = 1 - 0.8 * load; load * eff = 0.3 -> 0.8 L^2 - L + 0.3 = 0 -> L = 0.5 or 0.75
    # smallest: a = 0.5 * 1000 = 500
    assert _solve([0.0, 1.0], [1.0, 0.2], 300.0, 1000.0) == pytest.approx(500.0)


def test_smallest_root_across_pieces():
    # load * eff is 0.36 at load 0.4, 0.30 at 0.6 and 0.90 at 1.0, so 0.33 occurs three times.
    # First piece has eff = 0.9: a = 330 / 0.9 = 366.666...
    result = _solve([0.0, 0.4, 0.6, 1.0], [0.9, 0.9, 0.5, 0.9], 330.0, 1000.0)
    assert result == pytest.approx(330.0 / 0.9)


def test_only_root_is_in_a_later_piece():
    # load 0.7: eff = 0.5 + 0.4 * 0.1 / 0.4 = 0.6; 700 * 0.6 = 420
    # 420 exceeds the earlier local maximum of 360, so there is no smaller solution.
    result = _solve([0.0, 0.4, 0.6, 1.0], [0.9, 0.9, 0.5, 0.9], 420.0, 1000.0)
    assert result == pytest.approx(700.0)


@pytest.mark.parametrize("dc_wh", [10.0, 450.0, 1500.0, 4000.0, 6500.0, 9000.0])
def test_result_satisfies_defining_equation(dc_wh):
    rated_wh = 10000.0
    ac = _solve(CURVE_X, CURVE_Y, dc_wh, rated_wh)
    # a * efficiency(a / rated) must give back dc_wh
    assert ac * np.interp(ac / rated_wh, CURVE_X, CURVE_Y) == pytest.approx(dc_wh)


def test_ac_energy_increases_with_dc_energy_on_monotonic_output():
    # load * eff is strictly increasing for this curve, so more DC needs more AC.
    results = [_solve(CURVE_X, CURVE_Y, dc, 10000.0) for dc in np.linspace(100.0, 9300.0, 40)]
    assert np.all(np.diff(results) > 0)


def test_scaling_energy_and_rating_scales_result():
    # a/rated is unchanged, so 2790 -> 3000 at rating 10000 becomes 279 -> 300 at rating 1000
    assert _solve(CURVE_X, CURVE_Y, 279.0, 1000.0) == pytest.approx(300.0)


# NOT SETTLED: the layout of curve_x/curve_y and the role of inverter/points are not described (tests assume shape (inverters, points)); what are the array shapes and indexing?
# NOT SETTLED: a dc_wh that no load within the curve can deliver has no stated result; should the efficiency be extrapolated or held, or the energy capped or rejected?
