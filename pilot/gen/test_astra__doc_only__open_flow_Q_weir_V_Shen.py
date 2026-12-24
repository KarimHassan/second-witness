# generated: astra / doc-only / open_flow.Q_weir_V_Shen
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen


@pytest.mark.parametrize(
    "h1, angle, expected",
    [
        # Q = 0.59 * tan(10 degrees) * sqrt(9.80665) * (0.05 + 0.0028)**2.5
        (0.05, 20, 0.59 * np.tan(np.deg2rad(10)) * np.sqrt(9.80665) * 0.0528**2.5),
        # Q = 0.58 * tan(20 degrees) * sqrt(9.80665) * (0.10 + 0.0017)**2.5
        (0.10, 40, 0.58 * np.tan(np.deg2rad(20)) * np.sqrt(9.80665) * 0.1017**2.5),
        # Q = 0.575 * tan(30 degrees) * sqrt(9.80665) * (0.20 + 0.0012)**2.5
        (0.20, 60, 0.575 * np.tan(np.deg2rad(30)) * np.sqrt(9.80665) * 0.2012**2.5),
        # Q = 0.575 * tan(40 degrees) * sqrt(9.80665) * (0.35 + 0.001)**2.5
        (0.35, 80, 0.575 * np.tan(np.deg2rad(40)) * np.sqrt(9.80665) * 0.351**2.5),
        # Q = 0.58 * tan(50 degrees) * sqrt(9.80665) * (0.60 + 0.001)**2.5
        (0.60, 100, 0.58 * np.tan(np.deg2rad(50)) * np.sqrt(9.80665) * 0.601**2.5),
    ],
)
def test_tabulated_angles(h1, angle, expected):
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    "h1, angle, expected",
    [
        # Linear interpolation at 30 degrees:
        # C = (0.59 + 0.58)/2 = 0.585, k = (0.0028 + 0.0017)/2 = 0.00225
        # Q = 0.585 * tan(15 degrees) * sqrt(9.80665) * (0.10 + 0.00225)**2.5
        (0.10, 30, 0.585 * np.tan(np.deg2rad(15)) * np.sqrt(9.80665) * 0.10225**2.5),
        # Linear interpolation at 45 degrees, fraction = (45 - 40)/(60 - 40) = 0.25
        # C = 0.58 + 0.25*(0.575 - 0.58) = 0.57875
        # k = 0.0017 + 0.25*(0.0012 - 0.0017) = 0.001575
        # Q = 0.57875 * tan(22.5 degrees) * sqrt(9.80665) * (0.60 + 0.001575)**2.5
        (0.60, 45, 0.57875 * np.tan(np.deg2rad(22.5)) * np.sqrt(9.80665) * 0.601575**2.5),
        # Linear interpolation at 70 degrees:
        # C = (0.575 + 0.575)/2 = 0.575, k = (0.0012 + 0.001)/2 = 0.0011
        # Q = 0.575 * tan(35 degrees) * sqrt(9.80665) * (0.25 + 0.0011)**2.5
        (0.25, 70, 0.575 * np.tan(np.deg2rad(35)) * np.sqrt(9.80665) * 0.2511**2.5),
        # Linear interpolation at 95 degrees, fraction = (95 - 80)/(100 - 80) = 0.75
        # C = 0.575 + 0.75*(0.58 - 0.575) = 0.57875, k = 0.001
        # Q = 0.57875 * tan(47.5 degrees) * sqrt(9.80665) * (0.15 + 0.001)**2.5
        (0.15, 95, 0.57875 * np.tan(np.deg2rad(47.5)) * np.sqrt(9.80665) * 0.151**2.5),
    ],
)
def test_linearly_interpolated_angles(h1, angle, expected):
    assert Q_weir_V_Shen(h1, angle=angle) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("h1", [0.05, 0.10, 0.30, 0.60])
def test_default_and_explicit_90_degree_angle(h1):
    # Linear interpolation gives C = (0.575 + 0.58)/2 = 0.5775.
    # k = (0.001 + 0.001)/2 = 0.001, tan(90 degrees / 2) = 1.
    # Q = 0.5775 * 1 * sqrt(9.80665) * (h1 + 0.001)**2.5
    expected = 0.5775 * np.sqrt(9.80665) * (h1 + 0.001)**2.5
    assert Q_weir_V_Shen(h1) == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert Q_weir_V_Shen(h1, angle=90) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("h1", [0.05, 0.075, 0.15, 0.30, 0.60])
def test_corrected_head_at_60_degrees(h1):
    # C = 0.575, k = 0.0012, tan(60 degrees / 2) = 1/sqrt(3).
    # Q = 0.575 * sqrt(9.80665 / 3) * (h1 + 0.0012)**2.5
    expected = 0.575 * np.sqrt(9.80665 / 3.0) * (h1 + 0.0012)**2.5
    assert Q_weir_V_Shen(h1, angle=60) == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )
