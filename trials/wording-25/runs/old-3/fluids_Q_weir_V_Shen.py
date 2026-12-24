import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Standard gravity [m/s^2]. The documented example (0.21071725775478) matches this value.
G = 9.80665


def expected_flow(C, k, h1, angle):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # Linear interpolation at 45 deg, one quarter of the way from 40 to 60:
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-10)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q = 0.59*tan(10 deg)*sqrt(g)*(0.2 + 0.0028)^2.5
        (40, 0.58, 0.0017),   # Q = 0.58*tan(20 deg)*sqrt(g)*(0.2 + 0.0017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.2 + 0.0012)^2.5
        (80, 0.575, 0.001),   # Q = 0.575*tan(40 deg)*sqrt(g)*(0.2 + 0.001)^2.5
        (100, 0.58, 0.001),   # Q = 0.58*tan(50 deg)*sqrt(g)*(0.2 + 0.001)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.2, angle=angle)
    assert result == pytest.approx(expected_flow(C, k, 0.2, angle), rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # Midpoint of 20 and 40: C = (0.59 + 0.58)/2, k = (0.0028 + 0.0017)/2
        (30, 0.585, 0.00225),
        # Midpoint of 40 and 60: C = (0.58 + 0.575)/2, k = (0.0017 + 0.0012)/2
        (50, 0.5775, 0.00145),
        # Midpoint of 60 and 80: C = (0.575 + 0.575)/2, k = (0.0012 + 0.001)/2
        (70, 0.575, 0.0011),
        # Midpoint of 80 and 100: C = (0.575 + 0.58)/2, k = (0.001 + 0.001)/2
        (90, 0.5775, 0.001),
    ],
)
def test_interpolated_angles(angle, C, k):
    # Q = C*tan(angle/2)*sqrt(9.80665)*(0.3 + k)^2.5
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(C, k, 0.3, angle), rel=1e-9)


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.5 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(9.80665) * 0.501 ** 2.5
    assert Q_weir_V_Shen(0.5) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.35, 1.0])
def test_several_heads_at_60_degrees(h1):
    # Q = 0.575*tan(30 deg)*sqrt(9.80665)*(h1 + 0.0012)^2.5
    expected = 0.575 * (1.0 / np.sqrt(3.0)) * np.sqrt(9.80665) * (h1 + 0.0012) ** 2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(expected, rel=1e-9)


def test_head_exponent_includes_offset():
    # At 90 deg, Q(h1)/Q(h2) = ((h1 + 0.001)/(h2 + 0.001))^2.5
    # = (0.401/0.101)^2.5
    ratio = Q_weir_V_Shen(0.4) / Q_weir_V_Shen(0.1)
    assert ratio == pytest.approx((0.401 / 0.101) ** 2.5, rel=1e-9)


def test_flow_increases_with_head():
    flows = [Q_weir_V_Shen(h) for h in np.linspace(0.05, 1.0, 20)]
    assert np.all(np.diff(flows) > 0)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C of about 0.58, I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because these C values look like the discharge coefficient Ce of the Kindsvater-Shen form, so the documented equation would overpredict flow by about 33% and passing these tests would not show the flows are physically correct.
# LOOKS WRONG: "h2 > 0.45 m" and "h1/h2 <= 0.4" use an undefined h2 that is not an argument, I would expect it to be defined as the height of the notch apex above the channel bed, since h2 usually suggests a downstream head.
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit, I would expect no unit, because a ratio of two lengths is dimensionless.
