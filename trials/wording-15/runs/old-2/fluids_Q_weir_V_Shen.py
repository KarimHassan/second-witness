import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Standard gravity [m/s^2]; with this value the documented example is reproduced.
G = 9.80665


def documented_Q(h1, angle, C, k):
    # Q = C * tan(theta/2) * sqrt(g) * (h1 + k)^2.5, theta in degrees
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # theta = 45: C = 0.58 + (5/20)*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + (5/20)*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875 * 0.414214 * 3.131557 * 0.601575^2.5 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q = 0.59  * tan(10 deg) * sqrt(g) * (0.2028)^2.5
        (40, 0.58, 0.0017),   # Q = 0.58  * tan(20 deg) * sqrt(g) * (0.2017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575 * tan(30 deg) * sqrt(g) * (0.2012)^2.5
        (80, 0.575, 0.001),   # Q = 0.575 * tan(40 deg) * sqrt(g) * (0.2010)^2.5
        (100, 0.58, 0.001),   # Q = 0.58  * tan(50 deg) * sqrt(g) * (0.2010)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    expected = documented_Q(0.2, angle, C, k)
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),   # midway between 20 and 40 deg
        (50, 0.5775, 0.00145),  # midway between 40 and 60 deg
        (70, 0.575, 0.0011),    # midway between 60 and 80 deg
        (90, 0.5775, 0.001),    # midway between 80 and 100 deg
    ],
)
def test_interpolated_angles(angle, C, k):
    # Linear interpolation, as confirmed by the documented 45 degree example
    expected = documented_Q(0.3, angle, C, k)
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(expected, rel=1e-9)


def test_default_angle_is_90_degrees():
    # C = (0.575 + 0.58)/2 = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775 * 1 * sqrt(9.80665) * (0.101)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.101 ** 2.5
    assert Q_weir_V_Shen(0.1) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.25, 0.38])
def test_head_dependence(h1):
    # theta = 60: Q = 0.575 * tan(30 deg) * sqrt(g) * (h1 + 0.0012)^2.5
    expected = documented_Q(h1, 60, 0.575, 0.0012)
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C about 0.58, I would expect Q = (8/15)*sqrt(2*g)*C*tan(theta/2)*(h1+k)^2.5, because the tabulated C and k match the Kindsvater-Shen effective discharge coefficients, so the documented form (and the example) is about 33% too high; passing these tests only shows agreement with the docstring, not physical correctness.
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng.com", I would expect agreement if those curves use Kindsvater-Shen, and the documented equation without 8/15*sqrt(2) would give higher flows than that standard form, not lower.
# LOOKS WRONG: "h1/h2 <= 0.4 m", I would expect "h1/h2 <= 0.4" with no unit, because a ratio of two lengths is dimensionless.
