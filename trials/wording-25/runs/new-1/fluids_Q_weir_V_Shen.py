import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

G = 9.80665  # standard gravity, m/s^2


def expected_flow(h1, angle_deg, C, k):
    # Q = C*tan(theta/2)*sqrt(g)*(h1 + k)^2.5, as documented
    return C * np.tan(np.radians(angle_deg) / 2.0) * np.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.59, 0.0028),  # Q = 0.59*tan(10 deg)*sqrt(9.80665)*(0.3 + 0.0028)^2.5
        (40, 0.58, 0.0017),  # Q = 0.58*tan(20 deg)*sqrt(9.80665)*(0.3 + 0.0017)^2.5
        (60, 0.575, 0.0012),  # Q = 0.575*tan(30 deg)*sqrt(9.80665)*(0.3 + 0.0012)^2.5
        (80, 0.575, 0.001),  # Q = 0.575*tan(40 deg)*sqrt(9.80665)*(0.3 + 0.001)^2.5
        (100, 0.58, 0.001),  # Q = 0.58*tan(50 deg)*sqrt(9.80665)*(0.3 + 0.001)^2.5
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
        (30, 0.585, 0.00225),  # C = (0.59+0.58)/2, k = (0.0028+0.0017)/2
        (50, 0.5775, 0.00145),  # C = (0.58+0.575)/2, k = (0.0017+0.0012)/2
        (70, 0.575, 0.0011),  # C = (0.575+0.575)/2, k = (0.0012+0.001)/2
        (90, 0.5775, 0.001),  # C = (0.575+0.58)/2, k = (0.001+0.001)/2
    ],
)
def test_interpolated_angles(angle, C, k):
    assert Q_weir_V_Shen(0.2, angle=angle) == pytest.approx(
        expected_flow(0.2, angle, C, k), rel=1e-9
    )


def test_default_angle_is_90_degrees():
    # C = 0.5775, k = 0.001, tan(45 deg) = 1
    # Q = 0.5775*1*sqrt(9.80665)*(0.5 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(G) * 0.501**2.5
    assert Q_weir_V_Shen(0.5) == pytest.approx(expected, rel=1e-9)


def test_documented_example():
    # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
    # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
    # Q = 0.57875*tan(22.5 deg)*sqrt(9.80665)*(0.601575)^2.5 = 0.210717...
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.21071725775478, rel=1e-9)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.25, 1.0])
def test_head_dependence(h1):
    # 60 degrees: Q = 0.575*tan(30 deg)*sqrt(9.80665)*(h1 + 0.0012)^2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected_flow(h1, 60, 0.575, 0.0012), rel=1e-9
    )


# LOOKS WRONG: Q = C*tan(theta/2)*sqrt(g)*(h1+k)^2.5 is stated, but I expect Q = (8/15)*sqrt(2*g)*C*tan(theta/2)*(h1+k)^2.5, because C = 0.575-0.59 are Kindsvater-Shen discharge coefficients; the documented form is about 1.33 times higher, and these tests only confirm agreement with the documented form.
# LOOKS WRONG: "h1/h2 <= 0.4 m" gives a unit to a ratio of two lengths, and I would expect a dimensionless limit of 0.4.
# LOOKS WRONG: the limits use h2 and b, but neither is defined or passed to the function, and I would expect both to be defined so a user can check the limits.

# WORDING: "Most of these type of weir are 90 degrees" should be "Most weirs of this type have a 90 degree notch".
