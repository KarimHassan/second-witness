import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Documented equation: Q = C*tan(angle/2)*sqrt(g)*(h1 + k)**2.5
# g = 9.80665 m/s^2 (standard gravity; reproduces the docstring example)
# C and k are linearly interpolated in angle from the table in the Notes.
# The docstring example confirms linear interpolation:
#   C(45) = 0.58 + (5/20)*(0.575 - 0.58) = 0.57875
#   k(45) = 0.0017 + (5/20)*(0.0012 - 0.0017) = 0.001575
G = 9.80665


def expected_flow(h1, angle, C, k):
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_docstring_example():
    # 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.6 + 0.001575)**2.5 = 0.2107172...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-10)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),   # Q = 0.59*tan(10 deg)*sqrt(g)*(0.3 + 0.0028)**2.5
        (40, 0.58, 0.0017),   # Q = 0.58*tan(20 deg)*sqrt(g)*(0.3 + 0.0017)**2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.3 + 0.0012)**2.5
        (80, 0.575, 0.001),   # Q = 0.575*tan(40 deg)*sqrt(g)*(0.3 + 0.001)**2.5
        (100, 0.58, 0.001),   # Q = 0.58*tan(50 deg)*sqrt(g)*(0.3 + 0.001)**2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_flow(0.3, angle, C, k), rel=1e-9
    )


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (30, 0.585, 0.00225),   # C = (0.59 + 0.58)/2, k = (0.0028 + 0.0017)/2
        (50, 0.5775, 0.00145),  # C = (0.58 + 0.575)/2, k = (0.0017 + 0.0012)/2
        (70, 0.575, 0.0011),    # C = (0.575 + 0.575)/2, k = (0.0012 + 0.001)/2
        (90, 0.5775, 0.001),    # C = (0.575 + 0.58)/2, k = (0.001 + 0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    # Q = C*tan(angle/2)*sqrt(9.80665)*(0.2 + k)**2.5
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9
    )


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.4 + 0.001)**2.5
    expected = 0.5775 * np.sqrt(G) * 0.401 ** 2.5
    assert Q_weir_V_Shen(0.4) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.5, 1.0])
def test_head_dependence(h1):
    # At 60 deg: Q = 0.575*tan(30 deg)*sqrt(9.80665)*(h1 + 0.0012)**2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected_flow(h1, 60, 0.575, 0.0012), rel=1e-9
    )


# LOOKS WRONG: Q = C*tan(angle/2)*sqrt(g)*(h1+k)^2.5 is stated, but I expect Q = (8/15)*sqrt(2g)*C*tan(angle/2)*(h1+k)^2.5, because the tabulated C matches the Kindsvater-Shen discharge coefficient; the stated form (and example) would be about 33% high, and these tests only confirm agreement with the stated form.
# LOOKS WRONG: "Flows are lower than obtained by the curves at lmnoeng" is stated, but I expect the documented equation to give higher flows than a Kindsvater-Shen calculator, because it lacks the factor (8/15)*sqrt(2) = 0.754.
# LOOKS WRONG: "h1/h2 <= 0.4 m" is stated, but I expect "h1/h2 <= 0.4" with h2 defined, because a ratio of two lengths has no unit and h2 is not an explained quantity or parameter.
