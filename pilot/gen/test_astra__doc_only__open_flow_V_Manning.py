# generated: astra / doc-only / open_flow.V_Manning
import numpy as np
import pytest

from fluids.open_flow import V_Manning


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (1.0, 1.0, 1.0, 1.0),  # 1^(2/3) * sqrt(1) / 1 = 1
        (8.0, 0.01, 0.025, 16.0),  # 2^2 * 0.1 / 0.025 = 16
        (27.0, 0.0001, 0.03, 3.0),  # 3^2 * 0.01 / 0.03 = 3
        (0.125, 0.0004, 0.025, 0.2),  # 0.5^2 * 0.02 / 0.025 = 0.2
        (3.375, 0.0009, 0.015, 4.5),  # 1.5^2 * 0.03 / 0.015 = 4.5
        (0.001, 0.0025, 0.02, 0.025),  # 0.1^2 * 0.05 / 0.02 = 0.025
    ],
)
def test_manning_exact_values(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_manning_textbook_example():
    # Rh^(2/3) = cbrt(0.2859)^2, and S^(1/2) = sqrt(0.005236).
    expected = np.cbrt(0.2859) ** 2 * np.sqrt(0.005236) / 0.03
    assert V_Manning(0.2859, 0.005236, 0.03) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    "Rh, S, n",
    [
        (0.037, 0.000013, 0.011),
        (0.73, 0.0037, 0.024),
        (2.45, 0.017, 0.045),
        (12.8, 0.000021, 0.08),
    ],
)
def test_manning_general_values(Rh, S, n):
    expected = np.cbrt(Rh * Rh) * np.sqrt(S) / n  # cbrt(Rh^2) * sqrt(S) / n
    assert V_Manning(Rh, S, n) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_manning_rectangular_channel():
    width = 6.0
    depth = 1.5
    area = width * depth
    wetted_perimeter = width + 2.0 * depth
    Rh = area / wetted_perimeter  # 6 * 1.5 / (6 + 2 * 1.5) = 1 m
    expected = 2.0  # 1^(2/3) * sqrt(0.0016) / 0.02 = 0.04 / 0.02 = 2 m/s
    assert V_Manning(Rh=Rh, S=0.0016, n=0.02) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    "Rh, S, n, expected",
    [
        (0.0, 0.005, 0.03, 0.0),  # 0^(2/3) * sqrt(0.005) / 0.03 = 0
        (2.5, 0.0, 0.025, 0.0),  # 2.5^(2/3) * sqrt(0) / 0.025 = 0
        (0.0, 0.0, 0.04, 0.0),  # 0^(2/3) * sqrt(0) / 0.04 = 0
    ],
)
def test_manning_zero_velocity(Rh, S, n, expected):
    assert V_Manning(Rh, S, n) == expected
