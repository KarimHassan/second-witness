import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# These tests check agreement with the documented equation. See the first
# LOOKS WRONG line at the end before treating a pass as evidence of physical accuracy.

G = 9.80665  # standard gravity, m/s^2


def expected_Q(h1, angle, C, k):
    # Q = C*tan(angle/2)*sqrt(g)*(h1 + k)^2.5
    return C * np.tan(np.radians(angle) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


def test_docstring_example():
    # 45 deg is 1/4 of the way from 40 to 60:
    # C = 0.58 - 0.25*0.005 = 0.57875; k = 0.0017 - 0.25*0.0005 = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*0.601575^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-8)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),  # Q = 0.59*tan(10 deg)*sqrt(g)*(0.3 + 0.0028)^2.5
        (40, 0.58, 0.0017),  # Q = 0.58*tan(20 deg)*sqrt(g)*(0.3 + 0.0017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(g)*(0.3 + 0.0012)^2.5
        (80, 0.575, 0.001),  # Q = 0.575*tan(40 deg)*sqrt(g)*(0.3 + 0.001)^2.5
        (100, 0.58, 0.001),  # Q = 0.58*tan(50 deg)*sqrt(g)*(0.3 + 0.001)^2.5
    ],
)
def test_tabulated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_Q(0.3, angle, C, k), rel=1e-10
    )


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # Linear interpolation, as reproduced by the 45 deg docstring example
        (30, 0.585, 0.00225),  # (0.59+0.58)/2; (0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # (0.58+0.575)/2; (0.0017+0.0012)/2
        (70, 0.575, 0.0011),  # (0.575+0.575)/2; (0.0012+0.001)/2
        (90, 0.5775, 0.001),  # (0.575+0.58)/2; (0.001+0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    # Q = C*tan(angle/2)*sqrt(9.80665)*(0.2 + k)^2.5
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_Q(0.2, angle, C, k), rel=1e-10
    )


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.5 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.501 ** 2.5
    assert Q_weir_V_Shen(0.5) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.25, 1.0])
def test_head_dependence_at_60_degrees(h1):
    # Q = 0.575*tan(30 deg)*sqrt(9.80665)*(h1 + 0.0012)^2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected_Q(h1, 60, 0.575, 0.0012), rel=1e-10
    )


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 with C of about 0.58, expected Q = (8/15)*sqrt(2)*C*tan(theta/2)*sqrt(g)*(h1+k)^2.5, because the tabulated C and k are Kindsvater-Shen effective discharge coefficients and head corrections, so the documented form (and the example) gives flows about 1.33 times too high.
# LOOKS WRONG: "Flows are lower than obtained by the curves" at lmnoeng, expected agreement with the Kindsvater-Shen method or an explained difference, because the documented equation omits the factor (8/15)*sqrt(2) = 0.754 and so should give higher flows than that method, not lower.
# WORDING: "h1/h2 <= 0.4 m", should be "h1/h2 <= 0.4" because a ratio of heights has no unit (h2 and b should also be defined).
