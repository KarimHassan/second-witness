import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2


def expected_Q(h1, angle, C, k):
    # Q = C * tan(angle/2) * sqrt(g) * (h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # 45 deg is 1/4 of the way from 40 to 60:
    # C = 0.58 - 0.25*0.005 = 0.57875; k = 0.0017 - 0.25*0.0005 = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),  # 0.59*tan(10 deg)*sqrt(g)*(h1+0.0028)^2.5
        (40, 0.58, 0.0017),  # 0.58*tan(20 deg)*sqrt(g)*(h1+0.0017)^2.5
        (60, 0.575, 0.0012),  # 0.575*tan(30 deg)*sqrt(g)*(h1+0.0012)^2.5
        (80, 0.575, 0.001),  # 0.575*tan(40 deg)*sqrt(g)*(h1+0.001)^2.5
        (100, 0.58, 0.001),  # 0.58*tan(50 deg)*sqrt(g)*(h1+0.001)^2.5
    ],
)
@pytest.mark.parametrize("h1", [0.05, 0.2, 0.6])
def test_tabulated_angles(h1, angle, C, k):
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(expected_Q(h1, angle, C, k), rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),  # C=(0.59+0.58)/2; k=(0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # C=(0.58+0.575)/2; k=(0.0017+0.0012)/2
        (70, 0.575, 0.0011),  # C=(0.575+0.575)/2; k=(0.0012+0.001)/2
        (90, 0.5775, 0.001),  # C=(0.575+0.58)/2; k=(0.001+0.001)/2
    ],
)
def test_linear_interpolation_between_tabulated_angles(angle, C, k):
    # Linear interpolation is what reproduces the documented 45 deg example
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(expected_Q(0.3, angle, C, k), rel=1e-9)


def test_default_angle_is_90_degrees():
    # C=0.5775, k=0.001, tan(45 deg)=1
    # Q = 0.5775*1*sqrt(9.80665)*(0.301)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.301 ** 2.5
    assert Q_weir_V_Shen(0.3) == pytest.approx(expected, rel=1e-9)


def test_flow_increases_with_head():
    # (h1+k)^2.5 is strictly increasing in h1
    Q = [Q_weir_V_Shen(h1, angle=60) for h1 in [0.05, 0.1, 0.2, 0.4, 0.8]]
    assert np.all(np.diff(Q) > 0)


# LOOKS WRONG: Q = C*tan(θ/2)*sqrt(g)*(h1+k)^2.5 is stated, but I expect Q = (8/15)*sqrt(2)*C*tan(θ/2)*sqrt(g)*(h1+k)^2.5, because C of about 0.58 is the Kindsvater-Shen effective discharge coefficient; the stated form gives flows about 33% too high, and these tests only confirm agreement with the stated form.
# LOOKS WRONG: the limit "h1/h2 <= 0.4 m" gives a unit to a ratio of two lengths, which should be dimensionless; h2 is also never defined.
