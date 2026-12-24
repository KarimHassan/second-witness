# generated: astra / code-visible / weir-sign
import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (20, 0.590, 0.0028),
        (40, 0.580, 0.0017),
        (60, 0.575, 0.0012),
        (80, 0.575, 0.0010),
        (100, 0.580, 0.0010),
    ],
)
@pytest.mark.parametrize("h1", [0.05, 0.1, 0.3, 0.6, 1.0])
def test_tabulated_shen_coefficients(h1, angle, C, k):
    expected = C * np.tan(np.deg2rad(angle / 2)) * np.sqrt(9.80665) * (h1 + k) ** 2.5
    assert Q_weir_V_Shen(h1, angle) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "angle, C, k",
    [
        (25, 0.5875, 0.002525),
        (30, 0.5850, 0.002250),
        (45, 0.57875, 0.001575),
        (50, 0.5775, 0.001450),
        (70, 0.5750, 0.001100),
        (75, 0.5750, 0.001050),
        (90, 0.5775, 0.001000),
        (95, 0.57875, 0.001000),
    ],
)
@pytest.mark.parametrize("h1", [0.05, 0.2, 0.6])
def test_interpolated_shen_coefficients(h1, angle, C, k):
    expected = C * np.tan(np.deg2rad(angle / 2)) * np.sqrt(9.80665) * (h1 + k) ** 2.5
    assert Q_weir_V_Shen(h1, angle) == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    assert Q_weir_V_Shen(0.6, angle=45) == pytest.approx(
        0.21071725775478, rel=1e-12
    )


@pytest.mark.parametrize("h1", [0.05, 0.15, 0.6, 1.0])
def test_default_angle_is_90_degrees(h1):
    expected = 0.5775 * np.sqrt(9.80665) * (h1 + 0.001) ** 2.5
    assert Q_weir_V_Shen(h1) == pytest.approx(expected, rel=1e-12)
    assert Q_weir_V_Shen(h1) == pytest.approx(
        Q_weir_V_Shen(h1, angle=90), rel=1e-12
    )


@pytest.mark.parametrize(
    "angle, k",
    [
        (20, 0.0028),
        (45, 0.001575),
        (60, 0.0012),
        (90, 0.001),
        (100, 0.001),
    ],
)
def test_effective_head_power_law(angle, k):
    h1 = 0.05
    h2 = 0.25
    expected_ratio = ((h2 + k) / (h1 + k)) ** 2.5
    actual_ratio = Q_weir_V_Shen(h2, angle) / Q_weir_V_Shen(h1, angle)
    assert actual_ratio == pytest.approx(expected_ratio, rel=1e-12)


@pytest.mark.parametrize("angle", [20, 40, 45, 60, 80, 90, 100])
def test_discharge_positive_and_increasing_with_head(angle):
    heads = np.linspace(0.05, 1.0, 50)
    flows = np.array([Q_weir_V_Shen(h, angle) for h in heads])
    assert np.all(np.isfinite(flows))
    assert np.all(flows > 0)
    assert np.all(np.diff(flows) > 0)


@pytest.mark.parametrize("h1", [0.05, 0.1, 0.3, 0.6])
def test_discharge_increasing_with_notch_angle(h1):
    flows = np.array([Q_weir_V_Shen(h1, angle) for angle in range(20, 101)])
    assert np.all(np.diff(flows) > 0)
