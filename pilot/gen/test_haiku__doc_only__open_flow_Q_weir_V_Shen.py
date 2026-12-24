# generated: haiku / doc-only / open_flow.Q_weir_V_Shen
import math

import pytest

from fluids.open_flow import Q_weir_V_Shen

# The documented equation does not state g. Use 9.81 m/s^2; the relative
# tolerance below absorbs the difference from 9.80665 (about 2e-4 relative).
G = 9.81

# Tabulated coefficients from the function's Notes section.
ANGLES = [20, 40, 60, 80, 100]
CS = [0.59, 0.58, 0.575, 0.575, 0.58]
KS = [0.0028, 0.0017, 0.0012, 0.001, 0.001]
TABLE = {a: (c, k) for a, c, k in zip(ANGLES, CS, KS)}


def expected_Q(h1, C, k, angle_deg):
    # Q = C * tan(theta/2) * sqrt(g) * (h1 + k)^2.5
    return C * math.tan(math.radians(angle_deg) / 2) * math.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("h1", [0.05, 0.3, 0.6])
def test_matches_equation_at_tabulated_angles(angle, h1):
    C, k = TABLE[angle]
    got = Q_weir_V_Shen(h1, angle=angle)
    want = expected_Q(h1, C, k, angle)
    assert got == pytest.approx(want, rel=1e-3)


def test_hand_computed_value_angle60_h06():
    # angle 60, h1 = 0.6: C = 0.575, k = 0.0012
    # tan(30 deg) = 0.57735
    # sqrt(9.81) = 3.13209
    # (0.6 + 0.0012)^2.5 = 0.6012^2.5 = 0.28025
    # Q = 0.575 * 0.57735 * 3.13209 * 0.28025 = 0.2914 m^3/s
    assert Q_weir_V_Shen(0.6, angle=60) == pytest.approx(0.2914, rel=1e-3)


def test_hand_computed_value_angle60_h005():
    # angle 60, h1 = 0.05, k = 0.0012
    # (0.0512)^2.5 = 0.0512^2 * sqrt(0.0512) = 0.00262144 * 0.226274 = 0.00059312
    # Q = 0.575 * 0.57735 * 3.13209 * 0.00059312 = 6.168e-4 m^3/s
    assert Q_weir_V_Shen(0.05, angle=60) == pytest.approx(6.168e-4, rel=1e-3)


def test_height_dependence_is_power_2_5_in_h_plus_k():
    # Ratio of flows at two heights at the same angle cancels C, tan, and sqrt(g):
    # Q(0.4)/Q(0.1) = ((0.4 + k)/(0.1 + k))^2.5, with k = 0.0012 at 60 degrees.
    k = 0.0012
    q_low = Q_weir_V_Shen(0.1, angle=60)
    q_high = Q_weir_V_Shen(0.4, angle=60)
    want_ratio = ((0.4 + k) / (0.1 + k)) ** 2.5
    assert q_high / q_low == pytest.approx(want_ratio, rel=1e-9)


@pytest.mark.parametrize("angle", ANGLES)
def test_flow_strictly_increases_with_height(angle):
    heights = [0.05, 0.1, 0.2, 0.3, 0.4]
    flows = [Q_weir_V_Shen(h, angle=angle) for h in heights]
    assert all(b > a for a, b in zip(flows, flows[1:]))


def test_flow_strictly_increases_with_angle_at_fixed_height():
    # h1 = 0.6. Approximate values from the equation:
    # 40 deg ~ 0.1856, 60 deg ~ 0.2914, 80 deg ~ 0.4231, 100 deg ~ 0.6062
    h1 = 0.6
    flows = [Q_weir_V_Shen(h1, angle=a) for a in ANGLES]
    assert all(b > a for a, b in zip(flows, flows[1:]))


def test_angle_45_lies_between_tabulated_neighbours():
    # Interpolation at 45 degrees is not specified by the documentation, so
    # only bound the result by the 40 and 60 degree values from the equation:
    # Q(40) ~ 0.1856 < Q(45) < Q(60) ~ 0.2914 at h1 = 0.6.
    q40 = Q_weir_V_Shen(0.6, angle=40)
    q45 = Q_weir_V_Shen(0.6, angle=45)
    q60 = Q_weir_V_Shen(0.6, angle=60)
    assert q40 < q45 < q60


def test_default_angle_is_90_and_lies_between_80_and_100():
    # 90 degrees is not tabulated; bound it by the 80 and 100 degree values
    # computed from the equation at h1 = 0.6: Q(80) ~ 0.4231, Q(100) ~ 0.6062.
    default = Q_weir_V_Shen(0.6)
    assert default == Q_weir_V_Shen(0.6, angle=90)
    assert Q_weir_V_Shen(0.6, angle=80) < default < Q_weir_V_Shen(0.6, angle=100)


def test_returns_positive_finite_float():
    result = Q_weir_V_Shen(0.2, angle=60)
    assert isinstance(result, float)
    assert math.isfinite(result)
    assert result > 0
