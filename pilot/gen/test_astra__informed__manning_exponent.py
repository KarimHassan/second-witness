# generated: astra / informed / manning-exponent
import numpy as np
import pytest

from fluids.open_flow import V_Manning


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (1.0, 0.0001, 0.02, 0.5),  # 1^(2/3) * 0.01 / 0.02 = 0.5
        (0.125, 0.0004, 0.025, 0.2),  # (1/2)^2 * 0.02 / 0.025 = 0.2
        (0.008, 0.0025, 0.02, 0.1),  # (1/5)^2 * 0.05 / 0.02 = 0.1
        (3.375, 0.0016, 0.03, 3.0),  # (3/2)^2 * 0.04 / 0.03 = 3
        (8.0, 0.0009, 0.04, 3.0),  # 2^2 * 0.03 / 0.04 = 3
        (27.0, 0.0001, 0.03, 3.0),  # 3^2 * 0.01 / 0.03 = 3
    ],
)
def test_manning_known_velocities(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12)


def test_manning_documented_example():
    expected = np.cbrt(0.2859) ** 2 * np.sqrt(0.005236) / 0.03  # (∛0.2859)^2 * √0.005236 / 0.03
    assert V_Manning(0.2859, 0.005236, 0.03) == pytest.approx(expected, rel=1e-12)


def test_manning_rectangular_channel():
    width = 6.0
    depth = 3.0
    area = width * depth
    wetted_perimeter = width + 2.0 * depth
    Rh = area / wetted_perimeter
    expected = np.cbrt(2.25) * 2.0  # Rh = 18/12 = 1.5; ∛(1.5^2) * √0.0016 / 0.02 = 2∛2.25
    assert V_Manning(Rh, 0.0016, 0.02) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (0.0, 0.005, 0.03, 0.0),  # 0^(2/3) * √0.005 / 0.03 = 0
        (0.75, 0.0, 0.025, 0.0),  # 0.75^(2/3) * √0 / 0.025 = 0
        (0.0, 0.0, 0.04, 0.0),  # 0^(2/3) * √0 / 0.04 = 0
    ],
)
def test_manning_zero_velocity(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == expected


def test_manning_hydraulic_radius_scaling():
    baseline = V_Manning(0.3, 0.002, 0.035)
    expected = 4.0 * baseline  # (8Rh)^(2/3) / Rh^(2/3) = 8^(2/3) = 4
    assert V_Manning(2.4, 0.002, 0.035) == pytest.approx(expected, rel=1e-12)


def test_manning_slope_scaling():
    baseline = V_Manning(0.7, 0.001, 0.025)
    expected = 3.0 * baseline  # √(9S) / √S = √9 = 3
    assert V_Manning(0.7, 0.009, 0.025) == pytest.approx(expected, rel=1e-12)


def test_manning_roughness_scaling():
    baseline = V_Manning(0.7, 0.003, 0.02)
    expected = 0.5 * baseline  # (1/(2n)) / (1/n) = 1/2
    assert V_Manning(0.7, 0.003, 0.04) == pytest.approx(expected, rel=1e-12)
