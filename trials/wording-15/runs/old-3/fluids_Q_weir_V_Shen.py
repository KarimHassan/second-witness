import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity [m/s^2]


def expected_flow(h1, angle, C, k):
    # Documented equation: Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_docstring_example():
    # 45 deg, linear interpolation between 40 and 60 deg:
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*0.601575^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)
    assert expected_flow(0.6, 45, 0.57875, 0.001575) == pytest.approx(0.21071725775478, rel=1e-9)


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
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9
    )


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),  # midway 20-40: (0.59+0.58)/2, (0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # midway 40-60: (0.58+0.575)/2, (0.0017+0.0012)/2
        (70, 0.575, 0.0011),   # midway 60-80: (0.575+0.575)/2, (0.0012+0.001)/2
        (90, 0.5775, 0.001),   # midway 80-100: (0.575+0.58)/2, (0.001+0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_flow(0.3, angle, C, k), rel=1e-9
    )


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.15 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.151 ** 2.5
    assert Q_weir_V_Shen(0.15) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # At 60 deg: Q = 0.575*tan(30 deg)*sqrt(g)*(h1 + 0.0012)^2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected_flow(h1, 60, 0.575, 0.0012), rel=1e-9
    )


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C of about 0.58, but I would expect the Kindsvater-Shen form Q = (8/15)*sqrt(2g)*C*tan(theta/2)*(h1+k)^2.5, because these C values appear to be discharge coefficients for that form, so the documented equation (and its example) would give flows about 33% too high; passing these tests does not show the flow is physically correct.
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng.com", but I would expect the documented equation to give higher flows, because that calculator uses, as I recall, the Kindsvater-Shen form with the 8/15*sqrt(2) factor (about 0.754) that is absent here.
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit of metres, but I would expect no unit, because a ratio of two lengths is dimensionless.
