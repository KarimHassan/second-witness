import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2; reproduces the documented example
RTOL = 1e-10


def expected_flow(C, k, h1, angle):
    # Documented equation: Q = C*tan(angle/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # 45 deg is 1/4 of the way from 40 to 60 deg
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*0.414214*3.131557*0.601575^2.5 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=RTOL)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),  # Q = 0.59*tan(10 deg)*sqrt(g)*(0.3 + 0.0028)^2.5
        (40, 0.58, 0.0017),  # Q = 0.58*tan(20 deg)*sqrt(g)*(0.3 + 0.0017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.3 + 0.0012)^2.5
        (80, 0.575, 0.001),  # Q = 0.575*tan(40 deg)*sqrt(g)*(0.3 + 0.001)^2.5
        (100, 0.58, 0.001),  # Q = 0.58*tan(50 deg)*sqrt(g)*(0.3 + 0.001)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(C, k, 0.3, angle), rel=RTOL)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # C = (0.59 + 0.58)/2 = 0.585; k = (0.0028 + 0.0017)/2 = 0.00225
        (30, 0.585, 0.00225),
        # C = (0.58 + 0.575)/2 = 0.5775; k = (0.0017 + 0.0012)/2 = 0.00145
        (50, 0.5775, 0.00145),
        # C = (0.575 + 0.575)/2 = 0.575; k = (0.0012 + 0.001)/2 = 0.0011
        (70, 0.575, 0.0011),
        # C = (0.575 + 0.58)/2 = 0.5775; k = (0.001 + 0.001)/2 = 0.001
        (90, 0.5775, 0.001),
    ],
)
def test_interpolated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.2, angle=angle)
    assert result == pytest.approx(expected_flow(C, k, 0.2, angle), rel=RTOL)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_default_angle_is_90_degrees(h1):
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*sqrt(9.80665)*(h1 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * (h1 + 0.001) ** 2.5
    assert Q_weir_V_Shen(h1) == pytest.approx(expected, rel=RTOL)


def test_head_scaling_includes_k():
    # At 60 deg, k = 0.0012, so
    # Q(0.4)/Q(0.1) = ((0.4 + 0.0012)/(0.1 + 0.0012))^2.5 = (0.4012/0.1012)^2.5
    ratio = Q_weir_V_Shen(0.4, angle=60) / Q_weir_V_Shen(0.1, angle=60)
    assert ratio == pytest.approx((0.4012 / 0.1012) ** 2.5, rel=RTOL)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 is stated, but I expect Q = (8/15)*sqrt(2g)*C*tan(theta/2)*(h1+k)^2.5, because C near 0.58 is the Kindsvater-Shen discharge coefficient; the stated form (and the example, which these tests follow) gives flows about 33% higher.
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit to a ratio of two lengths, and I expect "h1/h2 <= 0.4" because the ratio is dimensionless.
