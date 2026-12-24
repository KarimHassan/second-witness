import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2


def expected_flow(h1, angle, C, k):
    # Documented equation: Q = C*tan(angle/2)*sqrt(g)*(h1 + k)^2.5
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
    assert Q_weir_V_Shen(0.3, angle=angle) == pytest.approx(
        expected_flow(0.3, angle, C, k), rel=1e-9
    )


@pytest.mark.parametrize(
    "angle, C, k",
    [
        # Linear interpolation, consistent with the documented 45 degree example
        (30, 0.585, 0.00225),    # C = (0.59 + 0.58)/2, k = (0.0028 + 0.0017)/2
        (50, 0.5775, 0.00145),   # C = (0.58 + 0.575)/2, k = (0.0017 + 0.0012)/2
        (70, 0.575, 0.0011),     # C = (0.575 + 0.575)/2, k = (0.0012 + 0.001)/2
        (90, 0.5775, 0.001),     # C = (0.575 + 0.58)/2, k = (0.001 + 0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9
    )


@pytest.mark.parametrize("h1", [0.06, 0.15, 0.6, 1.2])
def test_default_angle_is_90_degrees(h1):
    # Q = 0.5775*tan(45 deg)*sqrt(g)*(h1 + 0.001)^2.5
    assert Q_weir_V_Shen(h1) == pytest.approx(
        expected_flow(h1, 90, 0.5775, 0.001), rel=1e-9
    )


def test_documented_example():
    # C = 0.58 + (5/20)*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + (5/20)*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5 = about 0.210717
    result = Q_weir_V_Shen(0.6, angle=45)
    assert result == pytest.approx(0.21071725775478, rel=1e-9)
    assert result == pytest.approx(
        expected_flow(0.6, 45, 0.57875, 0.001575), rel=1e-9
    )


def test_head_dependence_includes_k():
    # At 60 degrees: Q(0.4)/Q(0.1) = ((0.4 + 0.0012)/(0.1 + 0.0012))^2.5
    ratio = Q_weir_V_Shen(0.4, angle=60) / Q_weir_V_Shen(0.1, angle=60)
    assert ratio == pytest.approx((0.4012 / 0.1012) ** 2.5, rel=1e-9)


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 is stated with C about 0.58, but I would expect (8/15)*sqrt(2)*C in place of C (Kindsvater-Shen), because these C values look like discharge coefficients Ce and the stated form gives about 33% too much flow (about 1.81*h^2.5 instead of 1.37*h^2.5 at 90 degrees); passing these tests only shows agreement with the docstring.
# LOOKS WRONG: the note says flows are lower than the lmnoeng curves, but I would expect the stated equation to give higher flows than standard V-notch curves, for the reason above.
# LOOKS WRONG: the limit is written "h1/h2 <= 0.4 m", but a ratio of two lengths is dimensionless, so the "m" should be removed.
