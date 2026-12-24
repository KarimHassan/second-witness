# generated: haiku / informed / manning-exponent
import numpy as np
import pytest

from fluids.open_flow import V_Manning

# The docstring equation is V = (1/n) * Rh**(2/3) * S**0.5, but the
# implementation computes Rh**(3/2). All expected values below come from the
# documented equation, so tests that depend on the Rh exponent are expected to
# FAIL against the current implementation. Tests that only check zeros or
# linear scaling in S and n pass either way.


def manning_reference(Rh, S, n):
    # Rh**(2/3) written as cbrt(Rh)**2, independent of the library code.
    return np.cbrt(Rh) ** 2 * np.sqrt(S) / n


def test_docstring_example_matches_cited_value():
    # Cengel example from the docstring. Check against the equation:
    # Rh**(2/3) = 0.2859**(2/3) = exp((2/3)*ln 0.2859) = exp(-0.834746) ~ 0.433982
    # S**0.5 = sqrt(0.005236) ~ 0.0723601
    # product ~ 0.433982 * 0.0723601 ~ 0.0314042
    # / n = 0.0314042 / 0.03 ~ 1.04681  (matches the cited 1.0467781958118971)
    V = V_Manning(0.2859, 0.005236, 0.03)
    assert V == pytest.approx(1.0467781958118971, rel=1e-9)


def test_docstring_example_matches_equation():
    # Same inputs, evaluated from the equation directly.
    V = V_Manning(0.2859, 0.005236, 0.03)
    assert V == pytest.approx(manning_reference(0.2859, 0.005236, 0.03), rel=1e-12)


def test_unit_inputs():
    # Rh=1, S=1, n=1: 1**(2/3) * sqrt(1) / 1 = 1 * 1 / 1 = 1
    assert V_Manning(1.0, 1.0, 1.0) == pytest.approx(1.0, rel=1e-12)


def test_rh_8_gives_4():
    # 8**(2/3) = (8**(1/3))**2 = 2**2 = 4; sqrt(1) = 1; /1 -> 4
    assert V_Manning(8.0, 1.0, 1.0) == pytest.approx(4.0, rel=1e-12)


def test_rh_27_gives_9():
    # 27**(2/3) = (27**(1/3))**2 = 3**2 = 9; sqrt(1) = 1; /1 -> 9
    assert V_Manning(27.0, 1.0, 1.0) == pytest.approx(9.0, rel=1e-12)


def test_rh_64_slope_one_sixteenth_gives_4():
    # 64**(2/3) = 4**2 = 16; sqrt(1/16) = 1/4; 16 * 0.25 = 4; /1 -> 4
    assert V_Manning(64.0, 1.0 / 16.0, 1.0) == pytest.approx(4.0, rel=1e-12)


def test_rh_8_slope_quarter_n_2_gives_1():
    # 8**(2/3) = 4; sqrt(0.25) = 0.5; 4 * 0.5 = 2; /2 -> 1
    assert V_Manning(8.0, 0.25, 2.0) == pytest.approx(1.0, rel=1e-12)


def test_slope_4_gives_2():
    # 1**(2/3) = 1; sqrt(4) = 2; /1 -> 2
    assert V_Manning(1.0, 4.0, 1.0) == pytest.approx(2.0, rel=1e-12)


def test_n_half_gives_2():
    # 1**(2/3) = 1; sqrt(1) = 1; /0.5 -> 2
    assert V_Manning(1.0, 1.0, 0.5) == pytest.approx(2.0, rel=1e-12)


def test_non_integer_power_value():
    # 2**(2/3) = exp((2/3)*ln 2) = 1.5874010519681994; sqrt(1) = 1; /1 -> 1.5874010519681994
    assert V_Manning(2.0, 1.0, 1.0) == pytest.approx(1.5874010519681994, rel=1e-12)


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.1, 0.001, 0.013),
        (0.5, 0.01, 0.025),
        (1.7, 0.0004, 0.035),
        (3.2, 0.02, 0.05),
        (10.0, 0.0001, 0.03),
    ],
)
def test_matches_equation_over_range(Rh, S, n):
    assert V_Manning(Rh, S, n) == pytest.approx(manning_reference(Rh, S, n), rel=1e-12)


@pytest.mark.parametrize("Rh, S, n", [(0.5, 0.01, 0.025), (2.0, 0.001, 0.03)])
def test_scaling_rh_by_8_multiplies_velocity_by_4(Rh, S, n):
    # (8*Rh)**(2/3) = 8**(2/3) * Rh**(2/3) = 4 * Rh**(2/3)
    assert V_Manning(8.0 * Rh, S, n) == pytest.approx(4.0 * V_Manning(Rh, S, n), rel=1e-12)


@pytest.mark.parametrize("Rh, S, n", [(0.5, 0.01, 0.025), (2.0, 0.001, 0.03)])
def test_scaling_slope_by_4_doubles_velocity(Rh, S, n):
    # sqrt(4*S) = 2 * sqrt(S)
    assert V_Manning(Rh, 4.0 * S, n) == pytest.approx(2.0 * V_Manning(Rh, S, n), rel=1e-12)


@pytest.mark.parametrize("Rh, S, n", [(0.5, 0.01, 0.025), (2.0, 0.001, 0.03)])
def test_doubling_n_halves_velocity(Rh, S, n):
    # 1/(2n) = (1/2) * (1/n)
    assert V_Manning(Rh, S, 2.0 * n) == pytest.approx(0.5 * V_Manning(Rh, S, n), rel=1e-12)


def test_zero_hydraulic_radius_gives_zero():
    # 0**(2/3) = 0; 0 * sqrt(S) / n = 0
    assert V_Manning(0.0, 0.01, 0.03) == pytest.approx(0.0, abs=1e-15)


def test_zero_slope_gives_zero():
    # Rh**(2/3) * sqrt(0) / n = Rh**(2/3) * 0 / n = 0
    assert V_Manning(2.0, 0.0, 0.03) == pytest.approx(0.0, abs=1e-15)


def test_velocity_increases_with_hydraulic_radius():
    # Rh**(2/3) is strictly increasing for Rh > 0, so V must be too.
    v1 = V_Manning(0.5, 0.01, 0.03)
    v2 = V_Manning(1.0, 0.01, 0.03)
    v3 = V_Manning(2.0, 0.01, 0.03)
    assert v1 < v2 < v3


def test_returns_float():
    assert isinstance(V_Manning(1.0, 0.01, 0.03), float)
