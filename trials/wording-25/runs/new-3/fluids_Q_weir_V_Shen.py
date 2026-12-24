import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Documented equation: Q = C * tan(angle/2) * sqrt(g) * (h1 + k)**2.5
# g is standard gravity, 9.80665 m/s^2; sqrt(g) = 3.131557
# These tests check agreement with the documented equation and example only.
# They do not validate that equation against Shen (see LOOKS WRONG below).
G = 9.80665


def test_docstring_example():
    # C = 0.58 + (45-40)/20*(0.575-0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012-0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)=0.414214 * 3.131557 * 0.601575**2.5=0.280688 = 0.210717
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize("angle, C, k", [
    (20, 0.59, 0.0028),
    (40, 0.58, 0.0017),
    (60, 0.575, 0.0012),
    (80, 0.575, 0.0010),
    (100, 0.58, 0.0010),
])
def test_tabulated_angles(angle, C, k):
    # Q = C * tan(angle/2) * sqrt(9.80665) * (0.3 + k)**2.5, with C and k from the table
    expected = C*np.tan(np.radians(angle/2))*np.sqrt(G)*(0.3 + k)**2.5
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("angle, C, k", [
    (30, 0.585, 0.00225),  # midway 20-40: (0.59+0.58)/2, (0.0028+0.0017)/2
    (50, 0.5775, 0.00145),  # midway 40-60: (0.58+0.575)/2, (0.0017+0.0012)/2
    (70, 0.575, 0.0011),  # midway 60-80: (0.575+0.575)/2, (0.0012+0.001)/2
    (90, 0.5775, 0.0010),  # midway 80-100: (0.575+0.58)/2, (0.001+0.001)/2
])
def test_interpolated_angles(angle, C, k):
    # Linear interpolation, as reproduced by the documented 45 degree example
    # Q = C * tan(angle/2) * sqrt(9.80665) * (0.3 + k)**2.5
    expected = C*np.tan(np.radians(angle/2))*np.sqrt(G)*(0.3 + k)**2.5
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(expected, rel=1e-9)


def test_default_angle_is_90():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775 * 1 * 3.131557 * 0.301**2.5=0.049707 = about 0.08989
    expected = 0.5775*np.sqrt(G)*0.301**2.5
    assert Q_weir_V_Shen(0.3) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # 90 degrees: Q = 0.5775 * 1 * sqrt(9.80665) * (h1 + 0.001)**2.5
    expected = 0.5775*np.sqrt(G)*(h1 + 0.001)**2.5
    assert Q_weir_V_Shen(h1, angle=90) == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: Q = C*tan(θ/2)*sqrt(g)*(h1+k)^2.5 is stated, but I expect Q = (8/15)*sqrt(2g)*C*tan(θ/2)*(h1+k)^2.5, because the tabulated C ≈ 0.58 is Kindsvater-Shen's Ce; the stated form and example would be about 33% high.
# LOOKS WRONG: "(h1/b)*tan(θ/2) < 2" is stated, but I expect a much tighter bound, because above 0.5 the water-surface width 2*h1*tan(θ/2) already exceeds the width b (taking b as channel width).
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit to a ratio of two lengths, and I expect "h1/h2 <= 0.4" because it is dimensionless.
# LOOKS WRONG: the limits use h2 and b, but neither is defined or an argument; I expect definitions (presumably notch height above the channel bed and channel width) so the limits can be checked.
# WORDING: "Most of these type of weir are 90 degrees" should be "Most weirs of this type are 90 degrees".
