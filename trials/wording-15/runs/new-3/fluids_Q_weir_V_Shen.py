import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Standard gravity, m/s^2. With this value and linear interpolation of C and k,
# the documented example (0.21071725775478) is reproduced by the equation.
G = 9.80665


def expected_flow(h1, angle, C, k):
    # Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5, with theta given in degrees
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # angle 45 is 1/4 of the way from 40 to 60:
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5
    #   = 0.750716*0.280688 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q(h1=0.3) = C*tan(10 deg)*3.131557*(0.3028)^2.5
        (40, 0.58, 0.0017),   # Q(h1=0.3) = C*tan(20 deg)*3.131557*(0.3017)^2.5
        (60, 0.575, 0.0012),  # Q(h1=0.3) = C*tan(30 deg)*3.131557*(0.3012)^2.5
        (80, 0.575, 0.001),   # Q(h1=0.3) = C*tan(40 deg)*3.131557*(0.3010)^2.5
        (100, 0.58, 0.001),   # Q(h1=0.3) = C*tan(50 deg)*3.131557*(0.3010)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(0.3, angle, C, k), rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),    # midway between 20 and 40
        (50, 0.5775, 0.00145),   # midway between 40 and 60
        (70, 0.575, 0.0011),     # midway between 60 and 80
        (90, 0.5775, 0.001),     # midway between 80 and 100
    ],
)
def test_interpolated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.2, angle=angle)
    assert result == pytest.approx(expected_flow(0.2, angle, C, k), rel=1e-9)


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.501)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.501 ** 2.5
    assert Q_weir_V_Shen(0.5) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.4, 1.0])
def test_head_dependence_at_90_degrees(h1):
    # Q = 0.5775*sqrt(9.80665)*(h1 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * (h1 + 0.001) ** 2.5
    assert Q_weir_V_Shen(h1, angle=90) == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C about 0.58, I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because these C and k values are Kindsvater-Shen discharge coefficients, so the documented form (and the example built on it) gives flows about 1.33 times too high; these tests check agreement with the documented equation, not its physical correctness.

# WORDING: "h1/h2 <= 0.4 m" gives a unit to a dimensionless ratio, and it should read "h1/h2 <= 0.4".
# WORDING: h2 and b appear in the limits without definitions, and they should be defined (presumably the notch height above the channel bed and the channel width).
