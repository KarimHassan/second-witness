import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Expected values follow the documented equation
#   Q = C*tan(angle/2)*sqrt(g)*(h1 + k)**2.5
# with C and k from the documented table.
# g is standard gravity, 9.80665 m/s^2, so sqrt(g) = 3.131557.
# Linear interpolation between table angles is inferred from the documented
# example at 45 degrees, which it reproduces.
G = 9.80665


def expected_flow(h1, angle, C, k):
    return C * np.tan(np.radians(angle) / 2) * np.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # 0.59*tan(10 deg)*3.131557*(0.3028)^2.5
        # = 0.59*0.176327*3.131557*0.050453 = 0.016437
        (20, 0.59, 0.0028),
        # 0.58*tan(20 deg)*3.131557*(0.3017)^2.5
        # = 0.58*0.363970*3.131557*0.049996 = 0.033052
        (40, 0.58, 0.0017),
        # 0.575*tan(30 deg)*3.131557*(0.3012)^2.5
        # = 0.575*0.577350*3.131557*0.049789 = 0.051761
        (60, 0.575, 0.0012),
        # 0.575*tan(40 deg)*3.131557*(0.301)^2.5
        # = 0.575*0.839100*3.131557*0.049707 = 0.075103
        (80, 0.575, 0.001),
        # 0.58*tan(50 deg)*3.131557*(0.301)^2.5
        # = 0.58*1.191754*3.131557*0.049707 = 0.107595
        (100, 0.58, 0.001),
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(0.3, angle, C, k), rel=1e-6)


def test_interpolated_angle_30():
    # C = (0.59 + 0.58)/2 = 0.585; k = (0.0028 + 0.0017)/2 = 0.00225
    # 0.585*tan(15 deg)*3.131557*(0.15225)^2.5
    # = 0.585*0.267949*3.131557*0.009045 = 0.004440
    result = Q_weir_V_Shen(0.15, angle=30)
    assert result == pytest.approx(expected_flow(0.15, 30, 0.585, 0.00225), rel=1e-6)


def test_documented_example_45():
    # C = 0.58 - 0.25*0.005 = 0.57875; k = 0.0017 - 0.25*0.0005 = 0.001575
    # 0.57875*tan(22.5 deg)*3.131557*(0.601575)^2.5
    # = 0.57875*0.414214*3.131557*0.280688 = 0.210717
    result = Q_weir_V_Shen(0.6, angle=45)
    assert result == pytest.approx(0.21071725775478, rel=1e-6)


def test_default_angle_is_90():
    # C = (0.575 + 0.58)/2 = 0.5775; k = 0.001
    # 0.5775*tan(45 deg)*3.131557*(0.201)^2.5
    # = 0.5775*1*3.131557*0.018113 = 0.032758
    result = Q_weir_V_Shen(0.2)
    assert result == pytest.approx(expected_flow(0.2, 90, 0.5775, 0.001), rel=1e-6)


def test_head_dependence_includes_k():
    # At 60 degrees, C and the angle term cancel in the ratio:
    # ((0.4 + 0.0012)/(0.1 + 0.0012))^2.5 = (0.4012/0.1012)^2.5
    ratio = Q_weir_V_Shen(0.4, angle=60) / Q_weir_V_Shen(0.1, angle=60)
    assert ratio == pytest.approx((0.4012 / 0.1012) ** 2.5, rel=1e-6)

# NOT SETTLED: The equation appears to omit (8/15)*sqrt(2) = 0.7542 for these C values; I would expect Q = (8/15)*sqrt(2*g)*C*tan(angle/2)*(h1+k)**2.5, about 24.6% lower, so passing these tests does not validate the prefactor. Can the author check it against Shen?
# NOT SETTLED: The table covers only 20 to 100 degrees; for angles outside it, should the function clamp C and k, extrapolate them, or raise an error?
# NOT SETTLED: The equation gives a nonzero flow at h1 = 0 because of k; should zero head return 0, and should heads below the 0.05 m limit be computed or rejected?
