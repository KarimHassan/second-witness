import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import solve_ac_for_charge_dc_energy


def _solve(x, y, dc_wh, rated_wh):
    """Solve for a single inverter, with curves laid out as [inverter, point]."""
    curve_x = np.array([x], dtype=np.float64)
    curve_y = np.array([y], dtype=np.float64)
    return solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, len(x), float(dc_wh), float(rated_wh))


def test_constant_efficiency():
    # a * 0.9 = 450 -> a = 500
    result = _solve([0.0, 1.0], [0.9, 0.9], 450.0, 1000.0)
    assert result == pytest.approx(500.0, rel=1e-9)


def test_rising_efficiency_solves_quadratic():
    # eff = 0.8 + 0.1 * a/1000; 0.0001 a^2 + 0.8 a - 425 = 0
    # a = (-0.8 + sqrt(0.64 + 0.17)) / 0.0002 = 500
    result = _solve([0.0, 1.0], [0.8, 0.9], 425.0, 1000.0)
    assert result == pytest.approx(500.0, rel=1e-9)


def test_falling_efficiency_takes_smaller_root():
    # eff = 0.95 - 0.1 * a/1000; -0.0001 a^2 + 0.95 a - 364 = 0
    # roots are 400 and 9100 -> 400
    result = _solve([0.0, 1.0], [0.95, 0.85], 364.0, 1000.0)
    assert result == pytest.approx(400.0, rel=1e-9)


@pytest.mark.parametrize(
    "dc_wh, expected_ac",
    [
        # a=200: load 0.10, eff = 0.5 + 0.4 * 0.10/0.2 = 0.70; dc = 200 * 0.70 = 140
        (140.0, 200.0),
        # a=700: load 0.35, eff = 0.9 + 0.06 * 0.15/0.3 = 0.93; dc = 700 * 0.93 = 651
        (651.0, 700.0),
        # a=1500: load 0.75, eff = 0.96 - 0.02 * 0.25/0.5 = 0.95; dc = 1500 * 0.95 = 1425
        (1425.0, 1500.0),
    ],
)
def test_each_piece_of_multi_point_curve(dc_wh, expected_ac):
    result = _solve([0.0, 0.2, 0.5, 1.0], [0.5, 0.9, 0.96, 0.94], dc_wh, 2000.0)
    assert result == pytest.approx(expected_ac, rel=1e-9)


def test_smallest_solution_across_pieces():
    # Piece 1: a * 1.0 = 450 -> a = 450 (load 0.45, valid)
    # Piece 2: eff = 1.6 - 1.2 * load also gives a = 930.2, which is larger
    result = _solve([0.0, 0.5, 1.0], [1.0, 1.0, 0.4], 450.0, 1000.0)
    assert result == pytest.approx(450.0, rel=1e-9)


def test_smallest_solution_within_one_piece():
    # Piece 1 gives at most 500, so the solution is on piece 2:
    # 1000 * load * (1.6 - 1.2 * load) = 520 -> 1.2 load^2 - 1.6 load + 0.52 = 0
    # load = (1.6 -/+ sqrt(2.56 - 2.496)) / 2.4 = 0.5613 or 0.7721 -> smaller one
    expected = 1000.0 * (1.6 - np.sqrt(0.064)) / 2.4
    result = _solve([0.0, 0.5, 1.0], [1.0, 1.0, 0.4], 520.0, 1000.0)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("ac_wh", [50.0, 333.0, 777.0, 1234.0, 2400.0, 2999.0])
def test_round_trip_satisfies_defining_equation(ac_wh):
    x = [0.0, 0.1, 0.3, 0.6, 1.0]
    y = [0.6, 0.85, 0.94, 0.96, 0.95]
    rated_wh = 3000.0
    # dc = a * efficiency(a / rated), efficiency linear between the points.
    # a * efficiency rises strictly on this curve, so the solution is unique.
    dc_wh = ac_wh * np.interp(ac_wh / rated_wh, x, y)
    result = _solve(x, y, dc_wh, rated_wh)
    assert result == pytest.approx(ac_wh, rel=1e-9)
    assert result * np.interp(result / rated_wh, x, y) == pytest.approx(dc_wh, rel=1e-9)


def test_scales_with_rated_energy():
    # load 0.5, eff = 0.85; rated 4000 -> a = 2000, dc = 2000 * 0.85 = 1700
    result = _solve([0.0, 1.0], [0.8, 0.9], 1700.0, 4000.0)
    assert result == pytest.approx(2000.0, rel=1e-9)


def test_inverter_index_selects_curve():
    curve_x = np.array([[0.0, 1.0], [0.0, 1.0]])
    curve_y = np.array([[0.9, 0.9], [0.8, 0.8]])
    # inverter 0: 360 / 0.9 = 400
    first = solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, 2, 360.0, 1000.0)
    # inverter 1: 360 / 0.8 = 450
    second = solve_ac_for_charge_dc_energy(curve_x, curve_y, 1, 2, 360.0, 1000.0)
    assert first == pytest.approx(400.0, rel=1e-9)
    assert second == pytest.approx(450.0, rel=1e-9)


def test_points_excludes_padding():
    curve_x = np.array([[0.0, 1.0, 0.0, 0.0]])
    curve_y = np.array([[0.8, 0.9, 0.1, 0.1]])
    # Only the first 2 points count: load 0.5, eff 0.85, dc = 500 * 0.85 = 425
    result = solve_ac_for_charge_dc_energy(curve_x, curve_y, 0, 2, 425.0, 1000.0)
    assert result == pytest.approx(500.0, rel=1e-9)


# NOT SETTLED: the result when no AC energy within the curve's load range delivers dc_wh, such as a large charge request; should the end efficiency be held, or should the result be capped, infinite or an error?
# NOT SETTLED: the layout of curve_x and curve_y is not stated (these tests assume [inverter, point] with efficiency as a fraction); is that the intended shape and unit?
