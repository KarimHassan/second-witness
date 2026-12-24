"""Tests for fluids.open_flow.Q_weir_V_Shen against Shen (1981), USGS WSP 1617-B.

Source (Eq. 1 with the effective head of Eq. 5):

    Q = C * (8/15) * sqrt(2*g) * tan(theta/2) * (h1 + k)**2.5

NOTE: the function's documentation differs from the source. The docstring
equation is Q = C*tan(theta/2)*sqrt(g)*(h1 + k)**2.5, which omits the factor
(8/15)*sqrt(2) = 0.7542472. Its example, Q(0.6, angle=45) = 0.21071725775478,
also omits it. The tabulated C values (0.575 to 0.59) are used here as the
nondimensional C of Eq. 1, so the factor is required. These tests follow the
source, and an implementation of the docstring equation will fail the
absolute-value tests, giving results about 32.6 % too high.

C and k are taken from the table in the documentation:
    angles = [20, 40, 60, 80, 100]
    C      = [0.59, 0.58, 0.575, 0.575, 0.58]
    k      = [0.0028, 0.0017, 0.0012, 0.001, 0.001]  (m)

Common constant, with g = 9.80665 m/s^2:
    (8/15)*sqrt(2*9.80665) = (8/15)*4.42869055 = 2.36196829

Most heads are chosen so that h1 + k = 0.25 m, for which
    0.25**2.5 = 0.5**5 = 0.03125
"""
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen


@pytest.mark.parametrize(
    "h1, angle, expected",
    [
        # h_e = 0.2472 + 0.0028 = 0.25; tan(10 deg) = 0.17632698
        # 2.36196829 * 0.59 * 0.17632698 * 0.03125 = 0.00767883
        (0.2472, 20, 0.00767883),
        # h_e = 0.2483 + 0.0017 = 0.25; tan(20 deg) = 0.36397023
        # 2.36196829 * 0.58 * 0.36397023 * 0.03125 = 0.01558181
        (0.2483, 40, 0.01558181),
        # h_e = 0.2488 + 0.0012 = 0.25; tan(30 deg) = 0.57735027
        # 2.36196829 * 0.575 * 0.57735027 * 0.03125 = 0.02450368
        (0.2488, 60, 0.02450368),
        # h_e = 0.249 + 0.001 = 0.25; tan(40 deg) = 0.83909963
        # 2.36196829 * 0.575 * 0.83909963 * 0.03125 = 0.03561275
        (0.249, 80, 0.03561275),
        # h_e = 0.249 + 0.001 = 0.25; tan(50 deg) = 1.19175359
        # 2.36196829 * 0.58 * 1.19175359 * 0.03125 = 0.05101978
        (0.249, 100, 0.05101978),
    ],
)
def test_source_equation_at_tabulated_angles(h1, angle, expected):
    # Tabulated angles need no interpolation of C or k.
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize(
    "h1, expected",
    [
        # h_e = 0.1588 + 0.0012 = 0.16; 0.16**2.5 = 0.4**5 = 0.01024
        # 2.36196829 * 0.575 * 0.57735027 * 0.01024 = 0.00802937
        (0.1588, 0.00802937),
        # h_e = 0.3588 + 0.0012 = 0.36; 0.36**2.5 = 0.6**5 = 0.07776
        # 2.36196829 * 0.575 * 0.57735027 * 0.07776 = 0.06097300
        (0.3588, 0.06097300),
    ],
)
def test_source_equation_at_other_heads(h1, expected):
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(expected, rel=2e-6)


def test_default_90_degree_notch():
    # Linear interpolation between 80 and 100 deg:
    #   C = (0.575 + 0.58)/2 = 0.5775, k = 0.001
    # h_e = 0.249 + 0.001 = 0.25; tan(45 deg) = 1
    # 2.36196829 * 0.5775 * 1 * 0.03125 = 0.04262615
    # The looser tolerance allows for the choice of interpolation method.
    assert Q_weir_V_Shen(0.249) == pytest.approx(0.04262615, rel=5e-3)


def test_documented_example_conditions_follow_source():
    # Linear interpolation at 45 deg:
    #   C = 0.58 - 0.005*(5/20) = 0.57875
    #   k = 0.0017 - 0.0005*(5/20) = 0.001575
    # h_e = 0.601575; h_e**2.5 = 0.280688; tan(22.5 deg) = 0.41421356
    # 2.36196829 * 0.57875 * 0.41421356 * 0.280688 = 0.158933
    # The docstring's 0.210717 lacks the factor (8/15)*sqrt(2):
    #   0.210717 * 0.7542472 = 0.158933
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(0.158933, rel=5e-3)


def test_default_angle_is_90_degrees():
    assert Q_weir_V_Shen(0.3) == pytest.approx(
        Q_weir_V_Shen(0.3, angle=90), rel=1e-12
    )


@pytest.mark.parametrize(
    "angle, k",
    [(20, 0.0028), (40, 0.0017), (60, 0.0012), (80, 0.001), (100, 0.001)],
)
def test_effective_head_power_law(angle, k):
    # With h_e = 0.36 and 0.16 at the same angle, everything but head cancels:
    # (0.36/0.16)**2.5 = 2.25**2.5 = 1.5**5 = 7.59375
    # This holds only if k is added to h1 and the exponent is 5/2.
    ratio = Q_weir_V_Shen(0.36 - k, angle=angle) / Q_weir_V_Shen(
        0.16 - k, angle=angle
    )
    assert ratio == pytest.approx(7.59375, rel=1e-9)


def test_flow_increases_with_head():
    flows = np.array([Q_weir_V_Shen(float(h)) for h in np.linspace(0.05, 0.6, 12)])
    assert np.all(flows > 0)
    assert np.all(np.diff(flows) > 0)


def test_flow_increases_with_notch_angle():
    flows = np.array([Q_weir_V_Shen(0.3, angle=a) for a in (20, 40, 60, 80, 100)])
    assert np.all(np.diff(flows) > 0)
