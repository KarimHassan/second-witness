import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2


def expected_Q(h1, angle, C, k):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),  # Q = 0.59*tan(10 deg)*sqrt(g)*(0.2028)^2.5
        (40, 0.58, 0.0017),  # Q = 0.58*tan(20 deg)*sqrt(g)*(0.2017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.2012)^2.5
        (80, 0.575, 0.001),  # Q = 0.575*tan(40 deg)*sqrt(g)*(0.201)^2.5
        (100, 0.58, 0.001),  # Q = 0.58*tan(50 deg)*sqrt(g)*(0.201)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.2, angle=angle)
    assert result == pytest.approx(expected_Q(0.2, angle, C, k), rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # Linear interpolation, as reproduced by the documented 45 degree example
        (30, 0.585, 0.00225),  # (0.59+0.58)/2, (0.0028+0.0017)/2
        (45, 0.57875, 0.001575),  # 0.58-0.25*0.005, 0.0017-0.25*0.0005
        (50, 0.5775, 0.00145),  # (0.58+0.575)/2, (0.0017+0.0012)/2
        (70, 0.575, 0.0011),  # (0.575+0.575)/2, (0.0012+0.001)/2
        (90, 0.5775, 0.001),  # (0.575+0.58)/2, (0.001+0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_Q(0.3, angle, C, k), rel=1e-9)


def test_documented_example():
    # 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5 = approx 0.210717
    result = Q_weir_V_Shen(0.6, angle=45)
    assert result == pytest.approx(0.21071725775478, rel=1e-9)


def test_default_angle_is_90_degrees():
    # 0.5775*tan(45 deg)*sqrt(9.80665)*(0.201)^2.5 = approx 0.03276
    result = Q_weir_V_Shen(0.2)
    assert result == pytest.approx(expected_Q(0.2, 90, 0.5775, 0.001), rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.35, 0.6, 1.0])
def test_head_dependence(h1):
    # Q = 0.5775*1*sqrt(g)*(h1 + 0.001)^2.5 at 90 degrees
    result = Q_weir_V_Shen(h1, angle=90)
    assert result == pytest.approx(expected_Q(h1, 90, 0.5775, 0.001), rel=1e-9)


def test_two_heads_follow_five_halves_power_of_effective_head():
    # Q(0.4)/Q(0.2) = ((0.4 + 0.0012)/(0.2 + 0.0012))^2.5 at 60 degrees
    ratio = Q_weir_V_Shen(0.4, angle=60) / Q_weir_V_Shen(0.2, angle=60)
    assert ratio == pytest.approx((0.4012 / 0.2012) ** 2.5, rel=1e-9)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C about 0.58, I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because the tabulated C and k match Kindsvater-Shen effective coefficients, so the documented form overpredicts flow by about 33% (these tests only confirm the documented form).
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng", I would expect higher flows from the documented equation if those curves use Kindsvater-Shen, because it omits the factor of about 0.754.
# LOOKS WRONG: "h1/h2 <= 0.4 m", I would expect "h1/h2 <= 0.4", because a ratio of two lengths is dimensionless.
# LOOKS WRONG: the limits use h2 and b without defining them, I would expect definitions (presumably crest height above the channel bed and channel width), because neither is a parameter and the limits cannot be checked without knowing what they are.
# WORDING: "Most of these type of weir are 90 degrees", should be "Most weirs of this type are 90 degrees".
