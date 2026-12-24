import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Standard gravity, m/s^2
G = 9.80665


def expected_flow(h1, angle, C, k):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5, theta in degrees
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q = 0.59*tan(10 deg)*sqrt(g)*(0.3 + 0.0028)^2.5
        (40, 0.58, 0.0017),   # Q = 0.58*tan(20 deg)*sqrt(g)*(0.3 + 0.0017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.3 + 0.0012)^2.5
        (80, 0.575, 0.001),   # Q = 0.575*tan(40 deg)*sqrt(g)*(0.3 + 0.001)^2.5
        (100, 0.58, 0.001),   # Q = 0.58*tan(50 deg)*sqrt(g)*(0.3 + 0.001)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    result = Q_weir_V_Shen(0.3, angle=angle)
    assert result == pytest.approx(expected_flow(0.3, angle, C, k), rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.2, 0.5, 1.0])
def test_head_dependence_at_60_degrees(h1):
    # Q = 0.575*tan(30 deg)*sqrt(9.80665)*(h1 + 0.0012)^2.5
    result = Q_weir_V_Shen(h1, angle=60)
    assert result == pytest.approx(expected_flow(h1, 60, 0.575, 0.0012), rel=1e-9)


def test_documented_example():
    # Linear interpolation a quarter of the way from 40 to 60 degrees:
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*0.4142136*3.1315571*(0.601575)^2.5 = 0.2107173
    result = Q_weir_V_Shen(0.6, angle=45)
    assert result == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),   # midway 20-40: C = (0.59+0.58)/2, k = (0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # midway 40-60: C = (0.58+0.575)/2, k = (0.0017+0.0012)/2
        (70, 0.575, 0.0011),    # midway 60-80: C = 0.575, k = (0.0012+0.001)/2
        (90, 0.5775, 0.001),    # midway 80-100: C = (0.575+0.58)/2, k = 0.001
    ],
)
def test_interpolated_angles(angle, C, k):
    # Linear interpolation, as reproduced by the documented 45 degree example
    result = Q_weir_V_Shen(0.25, angle=angle)
    assert result == pytest.approx(expected_flow(0.25, angle, C, k), rel=1e-9)


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.4 + 0.001)^2.5
    result = Q_weir_V_Shen(0.4)
    assert result == pytest.approx(expected_flow(0.4, 90, 0.5775, 0.001), rel=1e-9)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C about 0.58, I would expect Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because the tabulated C matches the Kindsvater-Shen discharge coefficient Ce and omitting (8/15)*sqrt(2) = 0.754 overpredicts flow by about 33% (the example and these tests follow the documented form).
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng", I would expect agreement or an explained difference, because the documented equation gives higher flows than the standard Kindsvater-Shen relation (about 1.81*h^2.5 against the usual 1.38*h^2.5 at 90 degrees).
# LOOKS WRONG: "h1/h2 <= 0.4 m", I would expect "h1/h2 <= 0.4", because a ratio of two lengths is dimensionless.
# LOOKS WRONG: the limits use h2 and b without defining them, I would expect definitions (such as notch height above the channel bed and channel width), because users cannot otherwise check the limits.
