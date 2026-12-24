import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Q = C * tan(angle/2) * sqrt(g) * (h1 + k)**2.5, with g = 9.80665 m/s^2.
# C and k are tabulated at 20, 40, 60, 80 and 100 degrees.
# Between those angles they are interpolated linearly. The documented 45 degree
# example is reproduced by linear interpolation.
G = 9.80665
RTOL = 1e-9


def expected_flow(h1, angle, C, k):
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_documented_example():
    # C = 0.58 + (45-40)/20*(0.575-0.58) = 0.57875
    # k = 0.0017 + (45-40)/20*(0.0012-0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*0.601575**2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=RTOL)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q = 0.59*tan(10 deg)*sqrt(g)*(0.2+0.0028)**2.5
        (40, 0.58, 0.0017),   # Q = 0.58*tan(20 deg)*sqrt(g)*(0.2+0.0017)**2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.2+0.0012)**2.5
        (80, 0.575, 0.001),   # Q = 0.575*tan(40 deg)*sqrt(g)*(0.2+0.001)**2.5
        (100, 0.58, 0.001),   # Q = 0.58*tan(50 deg)*sqrt(g)*(0.2+0.001)**2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=RTOL
    )


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),   # midway 20-40: (0.59+0.58)/2, (0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # midway 40-60: (0.58+0.575)/2, (0.0017+0.0012)/2
        (70, 0.575, 0.0011),    # midway 60-80: (0.575+0.575)/2, (0.0012+0.001)/2
        (90, 0.5775, 0.001),    # midway 80-100: (0.575+0.58)/2, (0.001+0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    # Q = C*tan(angle/2)*sqrt(9.80665)*(0.3+k)**2.5
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_flow(0.3, angle, C, k), rel=RTOL
    )


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*0.101**2.5
    expected = 0.5775 * np.sqrt(G) * 0.101 ** 2.5
    assert Q_weir_V_Shen(0.1) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.25, 0.38])
def test_head_dependence_at_90_degrees(h1):
    # Q = 0.5775*tan(45 deg)*sqrt(9.80665)*(h1+0.001)**2.5
    assert Q_weir_V_Shen(h1, angle=90) == pytest.approx(
        expected_flow(h1, 90, 0.5775, 0.001), rel=RTOL
    )


def test_flow_increases_with_head():
    # (h1+k)**2.5 is strictly increasing in h1
    flows = [Q_weir_V_Shen(h, angle=60) for h in np.linspace(0.05, 0.5, 10)]
    assert np.all(np.diff(flows) > 0)


# LOOKS WRONG: Q = C*tan(θ/2)*sqrt(g)*(h1+k)^2.5 is stated, I would expect Q = (8/15)*sqrt(2)*C*tan(θ/2)*sqrt(g)*(h1+k)^2.5, because the Kindsvater-Shen C values of about 0.58 are discharge coefficients, so the documented form (and its example) gives flows about 33% too high.
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng" is stated, I would expect agreement with the Kindsvater-Shen curves, and the documented equation would give higher flows than the standard form, not lower.
# LOOKS WRONG: (h1/b)*tan(θ/2) < 2 is stated, I would expect <= 0.2, which is the fully contracted weir limit consistent with the other limits listed.
# LOOKS WRONG: "h1/h2 <= 0.4 m" is stated, I would expect "h1/h2 <= 0.4" with no unit, because a ratio of two lengths is dimensionless.
