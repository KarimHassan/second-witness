import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2


def expected_Q(h1, angle, C, k):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_docstring_example():
    # 45 deg is 1/4 of the way from 40 to 60 deg:
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*0.601575^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize("angle, C, k", [
    (20, 0.59, 0.0028),   # Q = 0.59*tan(10 deg)*sqrt(g)*(0.3028)^2.5
    (40, 0.58, 0.0017),   # Q = 0.58*tan(20 deg)*sqrt(g)*(0.3017)^2.5
    (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.3012)^2.5
    (80, 0.575, 0.001),   # Q = 0.575*tan(40 deg)*sqrt(g)*(0.301)^2.5
    (100, 0.58, 0.001),   # Q = 0.58*tan(50 deg)*sqrt(g)*(0.301)^2.5
])
def test_tabulated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_Q(0.3, angle, C, k), rel=1e-10)


@pytest.mark.parametrize("angle, C, k", [
    (30, 0.585, 0.00225),   # midpoint of 20 and 40 deg
    (50, 0.5775, 0.00145),  # midpoint of 40 and 60 deg
    (70, 0.575, 0.0011),    # midpoint of 60 and 80 deg
    (90, 0.5775, 0.001),    # midpoint of 80 and 100 deg
])
def test_interpolated_angles(angle, C, k):
    # Linear interpolation, as reproduced by the docstring example
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_Q(0.2, angle, C, k), rel=1e-10)


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.151)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.151 ** 2.5
    assert Q_weir_V_Shen(0.15) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # 90 deg: Q = 0.5775*sqrt(g)*(h1 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * (h1 + 0.001) ** 2.5
    assert Q_weir_V_Shen(h1, angle=90) == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C of about 0.575-0.59, I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because these C values match the discharge coefficient Ce of the Kindsvater-Shen form, so the documented equation (and the example, which these tests follow) appears to overpredict flow by about 33% (factor 1/0.754).
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit to a ratio of two lengths, I would expect "h1/h2 <= 0.4" because the ratio is dimensionless.
