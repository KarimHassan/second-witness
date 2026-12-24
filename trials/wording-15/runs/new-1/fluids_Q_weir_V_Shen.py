import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)**2.5
# g is standard gravity, 9.80665 m/s^2, so sqrt(g) = 3.1315571
# C and k are linearly interpolated in angle. The documented example
# (h1=0.6, angle=45) is reproduced by this choice.
G = 9.80665


def expected_flow(h1, angle, C, k):
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # 0.59*tan(10 deg)*3.1315571*(0.2028)^2.5 = 0.325785*0.018521 = 0.006034
        (20, 0.59, 0.0028),
        # 0.58*tan(20 deg)*3.1315571*(0.2017)^2.5 = 0.661080*0.018271 = 0.012079
        (40, 0.58, 0.0017),
        # 0.575*tan(30 deg)*3.1315571*(0.2012)^2.5 = 1.039603*0.018158 = 0.018877
        (60, 0.575, 0.0012),
        # 0.575*tan(40 deg)*3.1315571*(0.201)^2.5 = 1.510921*0.018113 = 0.027367
        (80, 0.575, 0.001),
        # 0.58*tan(50 deg)*3.1315571*(0.201)^2.5 = 2.164586*0.018113 = 0.039207
        (100, 0.58, 0.001),
    ],
)
def test_tabulated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # midway 20-40: 0.585*tan(15 deg)*3.1315571*(0.20225)^2.5 = 0.009030
        (30, 0.585, 0.00225),
        # midway 40-60: C=(0.58+0.575)/2, k=(0.0017+0.0012)/2
        # 0.5775*tan(25 deg)*3.1315571*(0.20145)^2.5 = 0.843317*0.018214 = 0.015360
        (50, 0.5775, 0.00145),
        # midway 60-80: 0.575*tan(35 deg)*3.1315571*(0.2011)^2.5 = 1.260838*0.018136 = 0.022866
        (70, 0.575, 0.0011),
        # midway 80-100: 0.5775*tan(45 deg)*3.1315571*(0.201)^2.5 = 1.808474*0.018113 = 0.032757
        (90, 0.5775, 0.001),
    ],
)
def test_interpolated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9)


def test_documented_example():
    # C = 0.58 - 0.25*0.005 = 0.57875; k = 0.0017 - 0.25*0.0005 = 0.001575
    # 0.57875*tan(22.5 deg)*3.1315571*(0.601575)^2.5 = 0.750716*0.280688 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


def test_default_angle_is_90_degrees():
    # 0.5775*1*3.1315571*(0.601)^2.5 = 1.808474*0.279992 = 0.506356
    assert Q_weir_V_Shen(0.6) == pytest.approx(
        expected_flow(0.6, 90, 0.5775, 0.001), rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # at 60 deg: Q = 1.039603*(h1 + 0.0012)^2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected_flow(h1, 60, 0.575, 0.0012), rel=1e-9)


def test_flow_increases_with_head():
    # (h1 + k)^2.5 is strictly increasing in h1
    flows = [Q_weir_V_Shen(h1) for h1 in np.linspace(0.05, 1.0, 20)]
    assert np.all(np.diff(flows) > 0)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C of about 0.58, expected Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because these C values are Kindsvater-Shen discharge coefficients, so the stated form (and the example built on it) gives flows about 33% too high and conflicts with the note that flows are lower than the lmnoeng curves.

# WORDING: "h1/h2 <= 0.4 m" gives a unit to a dimensionless ratio (and h2 is undefined), it should read "h1/h2 <= 0.4", with h2 defined.
# WORDING: "Most of these type of weir are 90 degrees", it should read "Most weirs of this type are 90 degrees".
