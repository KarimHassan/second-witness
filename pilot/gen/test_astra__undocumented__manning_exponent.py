# generated: astra / undocumented / manning-exponent
import numpy as np
import pytest

from fluids.open_flow import V_Manning


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (1.0, 0.01, 0.025, 4.0),
        (8.0, 0.0025, 0.025, 8.0),
        (0.125, 0.0004, 0.02, 0.25),
        (27.0, 0.0016, 0.03, 12.0),
        (0.001, 0.01, 0.01, 0.1),
    ],
)
def test_manning_known_values(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.15, 0.0001, 0.013),
        (0.75, 0.002, 0.025),
        (2.5, 0.005, 0.035),
        (4.2, 0.0003, 0.04),
    ],
)
def test_manning_equation(Rh, S, n):
    expected = np.cbrt(Rh**2) * np.sqrt(S) / n
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12)


def test_hydraulic_radius_scaling():
    velocity = V_Manning(0.5, 0.001, 0.025)
    assert V_Manning(4.0, 0.001, 0.025) == pytest.approx(4.0 * velocity)


def test_slope_scaling():
    velocity = V_Manning(1.5, 0.001, 0.025)
    assert V_Manning(1.5, 0.004, 0.025) == pytest.approx(2.0 * velocity)


def test_roughness_scaling():
    velocity = V_Manning(1.5, 0.001, 0.025)
    assert V_Manning(1.5, 0.001, 0.05) == pytest.approx(0.5 * velocity)


@pytest.mark.parametrize("Rh, S", [(0.0, 0.001), (1.5, 0.0), (0.0, 0.0)])
def test_zero_velocity(Rh, S):
    assert V_Manning(Rh, S, 0.025) == 0.0
