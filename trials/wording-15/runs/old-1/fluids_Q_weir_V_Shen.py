import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity [m/s^2]


def expected_flow(h1, angle, C, k):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_docstring_example():
    # 45 deg is 1/4 of the way from 40 to 60: C = 0.57875, k = 0.001575
    # 0.57875*0.414214*3.131557*(0.601575)^2.5 = 0.750716*0.280688 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-10)


@pytest.mark.parametrize("angle, C, k", [
    (20, 0.59, 0.0028),   # 0.59*tan(10 deg)*sqrt(g)*(0.3028)^2.5
    (40, 0.58, 0.0017),   # 0.58*tan(20 deg)*sqrt(g)*(0.3017)^2.5
    (60, 0.575, 0.0012),  # 0.575*tan(30 deg)*sqrt(g)*(0.3012)^2.5
    (80, 0.575, 0.001),   # 0.575*tan(40 deg)*sqrt(g)*(0.301)^2.5
    (100, 0.58, 0.001),   # 0.58*tan(50 deg)*sqrt(g)*(0.301)^2.5
])
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(0.3, angle, C, k), rel=1e-10)


@pytest.mark.parametrize("angle, C, k", [
    (30, 0.585, 0.00225),     # midway 20-40: (0.59+0.58)/2, (0.0028+0.0017)/2
    (50, 0.5775, 0.00145),    # midway 40-60: (0.58+0.575)/2, (0.0017+0.0012)/2
    (70, 0.575, 0.0011),      # midway 60-80: (0.575+0.575)/2, (0.0012+0.001)/2
    (85, 0.57625, 0.001),     # 1/4 from 80 to 100: 0.575 + 0.25*0.005
])
def test_linearly_interpolated_angles(angle, C, k):
    # Linear interpolation is what reproduces the documented 45 deg example
    result = Q_weir_V_Shen(0.2, angle=angle)
    assert result == pytest.approx(expected_flow(0.2, angle, C, k), rel=1e-10)


def test_default_angle_is_90_degrees():
    # C = (0.575+0.58)/2 = 0.5775, k = 0.001, tan(45 deg) = 1
    # 0.5775*1*3.131557*(0.601)^2.5 = 1.808474*0.280014 = about 0.5064
    assert Q_weir_V_Shen(0.6) == pytest.approx(expected_flow(0.6, 90, 0.5775, 0.001), rel=1e-10)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # At 90 deg: Q = 0.5775*sqrt(g)*(h1 + 0.001)^2.5
    assert Q_weir_V_Shen(h1) == pytest.approx(expected_flow(h1, 90, 0.5775, 0.001), rel=1e-10)


def test_flow_increases_with_head():
    # (h1 + k)^2.5 is strictly increasing in h1
    flows = [Q_weir_V_Shen(h, angle=60) for h in (0.05, 0.1, 0.2, 0.4, 0.8)]
    assert np.all(np.diff(flows) > 0)


# LOOKS WRONG: the equation is Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, but I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because the listed C of about 0.58 matches the Kindsvater-Shen discharge coefficient Ce; as documented, flow is about 33% too high (1/0.754), and passing these tests does not show physical correctness.
# LOOKS WRONG: the notes say flows are lower than the LMNO Engineering curves, but I would expect the documented equation to give higher flows if those curves use Kindsvater-Shen with the 8/15*sqrt(2) factor.
# LOOKS WRONG: the limit is written "h1/h2 <= 0.4 m", but I would expect "h1/h2 <= 0.4" with no unit, because a ratio of two lengths is dimensionless.
