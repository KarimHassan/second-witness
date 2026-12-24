# generated: astra / informed / weir-sign
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen


@pytest.mark.parametrize(
    "h1, angle, expected",
    [
        # Q = 0.59 * tan(10 degrees) * sqrt(9.80665) * (0.05 + 0.0028)^2.5
        (0.05, 20, 0.59 * np.tan(np.deg2rad(10)) * np.sqrt(9.80665) * 0.0528**2.5),
        # Q = 0.58 * tan(20 degrees) * sqrt(9.80665) * (0.1 + 0.0017)^2.5
        (0.1, 40, 0.58 * np.tan(np.deg2rad(20)) * np.sqrt(9.80665) * 0.1017**2.5),
        # Q = 0.575 * tan(30 degrees) * sqrt(9.80665) * (0.2 + 0.0012)^2.5
        (0.2, 60, 0.575 * np.tan(np.deg2rad(30)) * np.sqrt(9.80665) * 0.2012**2.5),
        # Q = 0.575 * tan(40 degrees) * sqrt(9.80665) * (0.3 + 0.001)^2.5
        (0.3, 80, 0.575 * np.tan(np.deg2rad(40)) * np.sqrt(9.80665) * 0.301**2.5),
        # Q = 0.58 * tan(50 degrees) * sqrt(9.80665) * (0.4 + 0.001)^2.5
        (0.4, 100, 0.58 * np.tan(np.deg2rad(50)) * np.sqrt(9.80665) * 0.401**2.5),
    ],
)
def test_tabulated_angles(h1, angle, expected):
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    "h1, angle, expected",
    [
        # C = (0.59 + 0.58)/2 = 0.585, k = (0.0028 + 0.0017)/2 = 0.00225
        # Q = 0.585 * tan(15 degrees) * sqrt(9.80665) * (0.05 + 0.00225)^2.5
        (0.05, 30, 0.585 * np.tan(np.deg2rad(15)) * np.sqrt(9.80665) * 0.05225**2.5),
        # C = 0.58 + (5/20)*(0.575 - 0.58) = 0.57875
        # k = 0.0017 + (5/20)*(0.0012 - 0.0017) = 0.001575
        # Q = 0.57875 * tan(22.5 degrees) * sqrt(9.80665) * (0.6 + 0.001575)^2.5
        (0.6, 45, 0.57875 * np.tan(np.deg2rad(22.5)) * np.sqrt(9.80665) * 0.601575**2.5),
        # C = 0.575, k = (0.0012 + 0.001)/2 = 0.0011
        # Q = 0.575 * tan(35 degrees) * sqrt(9.80665) * (0.15 + 0.0011)^2.5
        (0.15, 70, 0.575 * np.tan(np.deg2rad(35)) * np.sqrt(9.80665) * 0.1511**2.5),
        # C = (0.575 + 0.58)/2 = 0.5775, k = 0.001
        # Q = 0.5775 * tan(45 degrees) * sqrt(9.80665) * (0.25 + 0.001)^2.5
        (0.25, 90, 0.5775 * np.sqrt(9.80665) * 0.251**2.5),
    ],
)
def test_interpolated_angles(h1, angle, expected):
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


def test_default_angle():
    # At 90 degrees, C = (0.575 + 0.58)/2 = 0.5775, k = 0.001, tan(45 degrees) = 1.
    # Q = 0.5775 * 1 * sqrt(9.80665) * (0.1 + 0.001)^2.5
    expected = 0.5775 * np.sqrt(9.80665) * 0.101**2.5
    assert Q_weir_V_Shen(0.1) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_effective_head_scaling():
    # At 20 degrees, k = 0.0028. The common C, tangent, and gravity factors cancel.
    # Q(0.1028)/Q(0.05) = ((0.1028 + 0.0028)/(0.05 + 0.0028))^2.5 = 2^2.5
    expected_ratio = 2.0**2.5
    actual_ratio = Q_weir_V_Shen(0.1028, angle=20) / Q_weir_V_Shen(0.05, angle=20)
    assert actual_ratio == pytest.approx(expected_ratio, rel=1e-12, abs=0.0)
