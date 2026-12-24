# generated: astra / code-visible / manning-exponent
import numpy as np
import pytest

from fluids.open_flow import V_Manning


def test_documented_example():
    assert V_Manning(0.2859, 0.005236, 0.03) == pytest.approx(
        1.0467781958118971, rel=1e-12
    )


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (1.0, 0.01, 0.025, 4.0),
        (8.0, 0.01, 0.025, 16.0),
        (0.125, 0.01, 0.025, 1.0),
        (27.0, 0.0004, 0.03, 6.0),
        (0.001, 0.04, 0.02, 0.1),
        (0.064, 0.0025, 0.04, 0.2),
    ],
)
def test_known_velocities(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Rh", [0.003, 0.17, 0.73, 1.0, 2.5, 15.7, 100.0])
@pytest.mark.parametrize("S", [1e-6, 0.00035, 0.005, 0.1])
@pytest.mark.parametrize("n", [0.01, 0.025, 0.07, 0.15])
def test_manning_equation(Rh, S, n):
    expected = np.cbrt(Rh) ** 2 * np.sqrt(S) / n
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.0, 0.005, 0.03),
        (0.75, 0.0, 0.025),
        (0.0, 0.0, 0.04),
    ],
)
def test_zero_velocity(Rh, S, n):
    assert V_Manning(Rh, S, n) == 0.0


def test_hydraulic_radius_scaling():
    velocity = V_Manning(0.4, 0.003, 0.025)
    assert V_Manning(3.2, 0.003, 0.025) == pytest.approx(
        4.0 * velocity, rel=1e-12
    )


def test_slope_scaling():
    velocity = V_Manning(0.4, 0.003, 0.025)
    assert V_Manning(0.4, 0.012, 0.025) == pytest.approx(
        2.0 * velocity, rel=1e-12
    )


def test_roughness_scaling():
    velocity = V_Manning(0.4, 0.003, 0.025)
    assert V_Manning(0.4, 0.003, 0.05) == pytest.approx(
        0.5 * velocity, rel=1e-12
    )
