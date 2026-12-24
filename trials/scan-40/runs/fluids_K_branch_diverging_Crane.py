import numpy as np
import pytest

from fluids.fittings import K_branch_diverging_Crane

# Notation used in the comments:
#   q  = Q_branch / (Q_run + Q_branch)   (the combined flow is the sum of the outlets)
#   b2 = (D_branch / D_run)**2
#   r  = q / b2
#   K  = G*(1 + H*r**2 - J*r*cos(angle))


def check(result, expected):
    assert result == pytest.approx(expected, rel=1e-9)


def test_documented_crane_example_7_36():
    # q = 0.01583/0.04108 = 0.385346, b2 = 1, r = q
    # G = 1 - 0.6q = 0.768793, H = 1, J = 2
    q = 0.01583 / (0.02525 + 0.01583)
    expected = (1 - 0.6 * q) * (1 + q**2 - 2 * q * np.cos(np.pi / 4))
    result = K_branch_diverging_Crane(0.146, 0.146, 0.02525, 0.01583, angle=45)
    check(result, expected)
    assert result == pytest.approx(0.4640, abs=5e-5)


def test_equal_diameter_tee():
    # q = 0.25, b2 = 1, G = 1 + 0.3*0.0625 = 1.01875, H = 0.3, J = 0
    # K = 1.01875*(1 + 0.3*0.0625) = 1.01875**2 = 1.0378515625
    check(K_branch_diverging_Crane(0.1, 0.1, 3.0, 1.0, angle=90), 1.0378515625)


def test_equal_diameter_tee_all_flow_to_branch():
    # q = 1, G = 1.3, K = 1.3*(1 + 0.3) = 1.69
    check(K_branch_diverging_Crane(0.1, 0.1, 0.0, 2.0), 1.69)


def test_default_angle_is_90():
    # Same case as the equal-diameter tee: K = 1.0378515625
    check(K_branch_diverging_Crane(0.1, 0.1, 3.0, 1.0), 1.0378515625)


@pytest.mark.parametrize(
    "D_branch, angle, expected",
    [
        (1.0, 90, 1.0),   # tee: G = 1 + 0.3*0 = 1, r = 0
        (0.5, 90, 1.0),   # tee: b2 = 0.25, G = 1, r = 0
        (0.5, 45, 1.1),   # wye: b2 = 0.25, G = 1.1 - 0, r = 0
        (0.8, 45, 1.0),   # wye: b2 = 0.64, G = 1.0 - 0, r = 0
    ],
)
def test_no_branch_flow(D_branch, angle, expected):
    check(K_branch_diverging_Crane(1.0, D_branch, 1.0, 0.0, angle=angle), expected)


def test_tee_small_branch():
    # q = 0.5, b2 = 0.25, r = 2, G = 1, H = 1, cos(90) = 0
    # K = 1 + 4 = 5
    check(K_branch_diverging_Crane(1.0, 0.5, 1.0, 1.0), 5.0)


def test_tee_large_unequal_branch():
    # q = 0.5, b2 = 0.81 > 2/3, G = 1 + 0.3*0.25 = 1.075, H = 1 (beta != 1)
    # r = 0.5/0.81, K = 1.075*(1 + r**2)
    expected = 1.075 * (1 + (0.5 / 0.81)**2)
    check(K_branch_diverging_Crane(1.0, 0.9, 1.0, 1.0), expected)


@pytest.mark.parametrize(
    "b2, G",
    [
        (0.66, 1.0),    # below 2/3: G = 1
        (0.68, 1.075),  # above 2/3: G = 1 + 0.3*0.25
    ],
)
def test_tee_area_ratio_threshold(b2, G):
    # q = 0.5, r = 0.5/b2, H = 1, K = G*(1 + r**2)
    expected = G * (1 + (0.5 / b2)**2)
    check(K_branch_diverging_Crane(1.0, np.sqrt(b2), 1.0, 1.0), expected)


def test_wye_small_branch_low_flow():
    # q = 0.2, b2 = 0.25, r = 0.8, G = 1.1 - 0.7*0.2 = 0.96
    # K = 0.96*(1 + 0.64 - 1.6*cos(45))
    expected = 0.96 * (1.64 - 1.6 * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, 0.5, 4.0, 1.0, angle=45), expected)


def test_wye_small_branch_high_flow():
    # q = 0.5, b2 = 0.25, r = 2, G = 0.85
    # K = 0.85*(1 + 4 - 4*cos(45))
    expected = 0.85 * (5 - 4 * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, 0.5, 1.0, 1.0, angle=45), expected)


def test_wye_large_branch_low_flow():
    # q = 0.25, b2 = 0.64, r = 0.390625, G = 1 - 0.6*0.25 = 0.85
    # 2*cos(60) = 1, so K = 0.85*(1 + r**2 - r)
    expected = 0.85 * (1 + 0.390625**2 - 0.390625)
    check(K_branch_diverging_Crane(1.0, 0.8, 3.0, 1.0, angle=60), expected)


def test_wye_large_branch_high_flow():
    # q = 0.8, b2 = 0.64, r = 1.25, G = 0.6
    # K = 0.6*(1 + 1.5625 - 2.5*cos(30))
    expected = 0.6 * (2.5625 - 2.5 * np.cos(np.pi / 6))
    check(K_branch_diverging_Crane(1.0, 0.8, 1.0, 4.0, angle=30), expected)


def test_wye_equal_diameters():
    # q = 0.5, b2 = 1, r = 0.5, G = 1 - 0.3 = 0.7, H = 1, J = 2
    # K = 0.7*(1.25 - cos(45))
    expected = 0.7 * (1.25 - np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, 1.0, 1.0, 1.0, angle=45), expected)


def test_wye_small_branch_flow_threshold_is_inclusive():
    # q = 2/5 = 0.4, b2 = 0.25, r = 1.6, G = 1.1 - 0.28 = 0.82
    expected = 0.82 * (1 + 1.6**2 - 3.2 * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, 0.5, 3.0, 2.0, angle=45), expected)


def test_wye_large_branch_flow_threshold_is_inclusive():
    # q = 3/5 = 0.6, b2 = 0.64, r = 0.9375, G = 1 - 0.36 = 0.64
    expected = 0.64 * (1 + 0.9375**2 - 1.875 * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, 0.8, 2.0, 3.0, angle=45), expected)


@pytest.mark.parametrize(
    "b2, G",
    [
        (0.34, 0.96),  # b2 <= 0.35: G = 1.1 - 0.7*0.2
        (0.36, 0.88),  # b2 > 0.35: G = 1.0 - 0.6*0.2
    ],
)
def test_wye_area_ratio_threshold(b2, G):
    # q = 0.2, r = 0.2/b2, K = G*(1 + r**2 - 2*r*cos(45))
    r = 0.2 / b2
    expected = G * (1 + r**2 - 2 * r * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(1.0, np.sqrt(b2), 4.0, 1.0, angle=45), expected)


@pytest.mark.parametrize(
    "angle, G",
    [
        (74, 0.96),  # wye rule: G = 1.1 - 0.7*0.2
        (75, 1.0),   # tee rule: b2 <= 2/3
    ],
)
def test_angle_threshold(angle, G):
    # q = 0.2, b2 = 0.25, r = 0.8, H = 1, J = 2
    expected = G * (1.64 - 1.6 * np.cos(np.radians(angle)))
    check(K_branch_diverging_Crane(1.0, 0.5, 4.0, 1.0, angle=angle), expected)


def test_equal_diameters_at_80_degrees_uses_general_H_and_J():
    # q = r = 0.5, G = 1 + 0.3*0.25 = 1.075, H = 1, J = 2 since angle != 90
    # K = 1.075*(1.25 - cos(80))
    expected = 1.075 * (1.25 - np.cos(np.radians(80)))
    check(K_branch_diverging_Crane(1.0, 1.0, 1.0, 1.0, angle=80), expected)


def test_depends_only_on_diameter_and_flow_ratios():
    # q = 0.2, b2 = 0.25 at any scale: K = 0.96*(1.64 - 1.6*cos(45))
    expected = 0.96 * (1.64 - 1.6 * np.cos(np.pi / 4))
    check(K_branch_diverging_Crane(0.2, 0.1, 0.04, 0.01, angle=45), expected)
    check(K_branch_diverging_Crane(2.0, 1.0, 40.0, 10.0, angle=45), expected)
