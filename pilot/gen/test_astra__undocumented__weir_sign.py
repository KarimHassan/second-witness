# generated: astra / undocumented / weir-sign
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen, Cs_Shen, angles_Shen, k_Shen


@pytest.mark.parametrize("h1", [0.01, 0.05, 0.2, 0.6, 1.0])
@pytest.mark.parametrize("angle, C, k", list(zip(angles_Shen, Cs_Shen, k_Shen)))
def test_tabulated_angles(h1, angle, C, k):
    theta = np.deg2rad(angle)
    half_angle_tangent = np.sin(theta) / (1.0 + np.cos(theta))
    effective_head = h1 - k
    expected = C * half_angle_tangent * effective_head**2 * np.sqrt(
        9.80665 * effective_head
    )
    assert Q_weir_V_Shen(h1, angle) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("h1", [0.01, 0.1, 0.6])
@pytest.mark.parametrize("i", range(len(angles_Shen) - 1))
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_interpolated_angles(h1, i, fraction):
    angle = (1.0 - fraction) * angles_Shen[i] + fraction * angles_Shen[i + 1]
    C = (1.0 - fraction) * Cs_Shen[i] + fraction * Cs_Shen[i + 1]
    k = (1.0 - fraction) * k_Shen[i] + fraction * k_Shen[i + 1]
    theta = np.deg2rad(angle)
    expected = (
        C
        * np.sin(theta)
        / (1.0 + np.cos(theta))
        * np.sqrt(9.80665 * (h1 - k) ** 5)
    )
    assert Q_weir_V_Shen(h1, angle) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("h1", [0.01, 0.1, 0.6, 1.0])
def test_default_right_angle(h1):
    C = np.interp(90.0, angles_Shen, Cs_Shen)
    k = np.interp(90.0, angles_Shen, k_Shen)
    expected = C * np.sqrt(9.80665 * (h1 - k) ** 5)
    assert Q_weir_V_Shen(h1) == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert Q_weir_V_Shen(h1) == Q_weir_V_Shen(h1, angle=90)


@pytest.mark.parametrize("angle, k", list(zip(angles_Shen, k_Shen)))
def test_zero_effective_head(angle, k):
    assert Q_weir_V_Shen(k, angle) == 0.0


@pytest.mark.parametrize("angle", [30, 45, 60, 75, 90])
@pytest.mark.parametrize("factor", [0.5, 2.0, 4.0])
def test_effective_head_scaling(angle, factor):
    k = np.interp(angle, angles_Shen, k_Shen)
    effective_head = 0.1
    base = Q_weir_V_Shen(k + effective_head, angle)
    scaled = Q_weir_V_Shen(k + factor * effective_head, angle)
    assert base > 0.0
    assert scaled / base == pytest.approx(factor**2.5, rel=1e-12)
