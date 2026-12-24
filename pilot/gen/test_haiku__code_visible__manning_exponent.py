# generated: haiku / code-visible / manning-exponent
import math

import numpy as np
import pytest

from fluids.open_flow import V_Manning

# NOTE: The implementation under test computes Rh**(3.0/2.) * sqrt(S) / n.
# The documented Manning equation is V = (1/n) * Rh**(2/3) * S**0.5, and the
# docstring example (1.0467781958118971) matches the 2/3 exponent. Tests that
# check the documented equation are expected to FAIL against the current
# implementation; those failures are the evidence of the defect.


def _manning_reference(Rh, S, n):
    return (1.0 / n) * Rh ** (2.0 / 3.0) * math.sqrt(S)


def test_docstring_example_value():
    assert V_Manning(0.2859, 0.005236, 0.03) == pytest.approx(
        1.0467781958118971, rel=1e-9
    )


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.1, 0.001, 0.013),
        (0.5, 0.0002, 0.035),
        (2.0, 0.01, 0.025),
        (0.2859, 0.005236, 0.03),
        (10.0, 0.0001, 0.05),
    ],
)
def test_matches_manning_formula(Rh, S, n):
    assert V_Manning(Rh, S, n) == pytest.approx(
        _manning_reference(Rh, S, n), rel=1e-9
    )


@pytest.mark.parametrize("S, n", [(0.01, 0.02), (0.0004, 0.03), (1.0, 1.0)])
def test_unit_hydraulic_radius_gives_sqrt_slope_over_n(S, n):
    # With Rh = 1 any power of Rh equals 1, so this holds for either exponent.
    assert V_Manning(1.0, S, n) == pytest.approx(math.sqrt(S) / n, rel=1e-12)


def test_radius_scaling_is_two_thirds_power():
    Rh, S, n = 0.3, 0.002, 0.03
    ratio = V_Manning(2.0 * Rh, S, n) / V_Manning(Rh, S, n)
    assert ratio == pytest.approx(2.0 ** (2.0 / 3.0), rel=1e-9)


def test_slope_scaling_is_square_root():
    Rh, S, n = 0.4, 0.001, 0.02
    ratio = V_Manning(Rh, 4.0 * S, n) / V_Manning(Rh, S, n)
    assert ratio == pytest.approx(2.0, rel=1e-12)


def test_velocity_inversely_proportional_to_n():
    Rh, S = 0.5, 0.003
    ratio = V_Manning(Rh, S, 0.02) / V_Manning(Rh, S, 0.04)
    assert ratio == pytest.approx(2.0, rel=1e-12)


def test_zero_slope_gives_zero_velocity():
    assert V_Manning(0.5, 0.0, 0.03) == 0.0


def test_zero_radius_gives_zero_velocity():
    assert V_Manning(0.0, 0.001, 0.03) == 0.0


def test_velocity_increases_monotonically_with_radius():
    S, n = 0.001, 0.03
    radii = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    values = [V_Manning(Rh, S, n) for Rh in radii]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_positive_inputs_give_positive_velocity():
    assert V_Manning(0.25, 0.005, 0.03) > 0.0


def test_accepts_numpy_float64_inputs():
    Rh, S, n = np.float64(0.2859), np.float64(0.005236), np.float64(0.03)
    assert np.isfinite(V_Manning(Rh, S, n))
    assert V_Manning(Rh, S, n) == pytest.approx(
        _manning_reference(0.2859, 0.005236, 0.03), rel=1e-9
    )
