# generated: haiku / undocumented / manning-exponent
# Tests for fluids.open_flow.V_Manning, the Manning equation in SI units:
#     V = (1/n) * Rh**(2/3) * sqrt(S)
# The current implementation uses Rh**(3/2), not Rh**(2/3). Tests that depend
# on the hydraulic-radius exponent are expected to FAIL until that is fixed.

import math

import numpy as np
import pytest

from fluids.open_flow import V_Manning


def _manning_reference(Rh, S, n):
    return (1.0 / n) * Rh ** (2.0 / 3.0) * math.sqrt(S)


def test_known_value_typical_channel():
    # Rh^(2/3) = 4, sqrt(S) = 0.1, so V = 4 * 0.1 / 0.013
    expected = 4.0 * 0.1 / 0.013
    assert V_Manning(8.0, 0.01, 0.013) == pytest.approx(expected, rel=1e-12)


def test_hydraulic_radius_exponent_is_two_thirds():
    # 27^(2/3) = 9 exactly; with n = 1 and S = 1, V must equal 9.
    # Rh**1.5 would give about 140.3 here, so this detects the exponent bug.
    assert V_Manning(27.0, 1.0, 1.0) == pytest.approx(9.0, rel=1e-12)


def test_known_value_fractional_power():
    # 16^(2/3) = 2^(8/3); sqrt(0.0004) = 0.02 and n = 0.02 cancel.
    assert V_Manning(16.0, 0.0004, 0.02) == pytest.approx(2.0 ** (8.0 / 3.0), rel=1e-12)


def test_slope_enters_as_square_root():
    # With Rh = 1 and n = 1, V = sqrt(S). S = 0.25 gives 0.5.
    assert V_Manning(1.0, 0.25, 1.0) == pytest.approx(0.5, rel=1e-12)


def test_quadrupling_slope_doubles_velocity():
    v1 = V_Manning(2.0, 0.001, 0.015)
    v2 = V_Manning(2.0, 0.004, 0.015)
    assert v2 == pytest.approx(2.0 * v1, rel=1e-12)


def test_velocity_inversely_proportional_to_roughness():
    v1 = V_Manning(3.0, 0.002, 0.012)
    v2 = V_Manning(3.0, 0.002, 0.024)
    assert v2 == pytest.approx(0.5 * v1, rel=1e-12)


def test_velocity_scales_as_two_thirds_power_of_radius():
    # Multiplying Rh by 8 should multiply V by 8^(2/3) = 4.
    v1 = V_Manning(1.5, 0.005, 0.03)
    v2 = V_Manning(12.0, 0.005, 0.03)
    assert v2 / v1 == pytest.approx(4.0, rel=1e-12)


def test_zero_slope_gives_zero_velocity():
    assert V_Manning(2.0, 0.0, 0.015) == pytest.approx(0.0, abs=1e-15)


def test_zero_hydraulic_radius_gives_zero_velocity():
    assert V_Manning(0.0, 0.001, 0.015) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.1, 0.0001, 0.011),
        (0.5, 0.002, 0.013),
        (1.0, 0.01, 0.025),
        (2.5, 0.0005, 0.035),
        (10.0, 0.0002, 0.030),
        (50.0, 0.00005, 0.045),
    ],
)
def test_matches_reference_formula(Rh, S, n):
    assert V_Manning(Rh, S, n) == pytest.approx(_manning_reference(Rh, S, n), rel=1e-12)


def test_accepts_numpy_float_inputs():
    Rh, S, n = np.float64(4.0), np.float64(0.009), np.float64(0.014)
    expected = (1.0 / n) * np.power(Rh, 2.0 / 3.0) * np.sqrt(S)
    assert V_Manning(Rh, S, n) == pytest.approx(float(expected), rel=1e-12)


def test_result_is_positive_for_positive_inputs():
    assert V_Manning(1.2, 0.003, 0.02) > 0.0
