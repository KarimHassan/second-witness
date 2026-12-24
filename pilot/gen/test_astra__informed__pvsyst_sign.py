# generated: astra / informed / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_default_parameters():
    expected = 37.93103448275862  # 10 + 0.9 * 1000 * (1 - 0.1) / 29
    assert pvsyst_cell(1000, 10) == pytest.approx(expected)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 47.93103448275862),  # 20 + 0.9 * 1000 * (1 - 0.1) / 29
        (15.0, 74.0),  # 20 + 0.9 * 1000 * (1 - 0.1) / 15
        (20.0, 60.5),  # 20 + 0.9 * 1000 * (1 - 0.1) / 20
    ],
    ids=["freestanding", "insulated", "semi_integrated"],
)
def test_mounting_configurations(u_c, expected):
    result = pvsyst_cell(1000, 20, u_c=u_c, u_v=0.0)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "efficiency, expected",
    [
        (0.0, 57.0),  # 25 + 0.8 * 800 * (1 - 0.0) / 20
        (0.15, 52.2),  # 25 + 0.8 * 800 * (1 - 0.15) / 20
        (0.25, 49.0),  # 25 + 0.8 * 800 * (1 - 0.25) / 20
        (1.0, 25.0),  # 25 + 0.8 * 800 * (1 - 1.0) / 20
    ],
)
def test_module_efficiency(efficiency, expected):
    result = pvsyst_cell(
        800, 25, u_c=20.0, module_efficiency=efficiency, alpha_absorption=0.8
    )
    assert result == pytest.approx(expected)


def test_efficiency_from_dc_power_and_module_area():
    poa_global = 1000.0
    module_area = 2.0
    dc_power = 400.0
    efficiency = dc_power / (poa_global * module_area)  # 400 / (1000 * 2) = 0.2
    expected = 49.0  # 25 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 2)
    result = pvsyst_cell(
        poa_global, 25, wind_speed=2.0, u_c=20.0, u_v=5.0,
        module_efficiency=efficiency,
    )
    assert result == pytest.approx(expected)


def test_zero_irradiance():
    expected = -8.5  # -8.5 + 0.9 * 0 * (1 - 0.1) / (29 + 3 * 4)
    assert pvsyst_cell(0, -8.5, wind_speed=4, u_v=3) == pytest.approx(expected)


def test_zero_absorption():
    expected = 18.0  # 18 + 0 * 1000 * (1 - 0.1) / 29
    assert pvsyst_cell(1000, 18, alpha_absorption=0.0) == pytest.approx(expected)


def test_default_wind_speed():
    expected = 42.5  # 20 + 0.9 * 1000 * (1 - 0.1) / (29 + 7 * 1)
    assert pvsyst_cell(1000, 20, u_v=7.0) == pytest.approx(expected)


def test_wind_dependent_heat_loss():
    wind_speed = np.array([0.0, 2.0, 5.0])
    expected = np.array([
        50.0,  # 20 + 0.8 * 1000 * (1 - 0.25) / (20 + 4 * 0)
        41.42857142857143,  # 20 + 0.8 * 1000 * (1 - 0.25) / (20 + 4 * 2)
        35.0,  # 20 + 0.8 * 1000 * (1 - 0.25) / (20 + 4 * 5)
    ])
    result = pvsyst_cell(
        1000, 20, wind_speed=wind_speed, u_c=20.0, u_v=4.0,
        module_efficiency=0.25, alpha_absorption=0.8,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_wind_has_no_effect_when_u_v_is_zero():
    wind_speed = np.array([0.0, 1.0, 10.0])
    expected = np.full(3, 47.0)  # 20 + 0.9 * 500 * (1 - 0.1) / (15 + 0 * WS)
    result = pvsyst_cell(500, 20, wind_speed=wind_speed, u_c=15.0, u_v=0.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_vectorized_inputs():
    poa_global = np.array([0.0, 400.0, 800.0, 1000.0])
    temp_air = np.array([-10.0, -5.0, 15.0, 30.0])
    wind_speed = np.array([1.0, 0.0, 2.0, 5.0])
    efficiency = np.array([0.1, 0.25, 0.125, 0.2])
    absorption = np.array([0.9, 0.8, 0.8, 0.9])
    expected = np.array([
        -10.0,  # -10 + 0.9 * 0 * (1 - 0.1) / (20 + 4 * 1)
        7.0,  # -5 + 0.8 * 400 * (1 - 0.25) / (20 + 4 * 0)
        35.0,  # 15 + 0.8 * 800 * (1 - 0.125) / (20 + 4 * 2)
        48.0,  # 30 + 0.9 * 1000 * (1 - 0.2) / (20 + 4 * 5)
    ])
    result = pvsyst_cell(
        poa_global, temp_air, wind_speed=wind_speed, u_c=20.0, u_v=4.0,
        module_efficiency=efficiency, alpha_absorption=absorption,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_numpy_broadcasting():
    poa_global = np.array([[400.0], [800.0]])
    efficiency = np.array([0.25, 0.125])
    wind_speed = np.array([0.0, 2.0])
    expected = np.array([
        [
            22.0,  # 10 + 0.8 * 400 * (1 - 0.25) / (20 + 4 * 0)
            20.0,  # 10 + 0.8 * 400 * (1 - 0.125) / (20 + 4 * 2)
        ],
        [
            34.0,  # 10 + 0.8 * 800 * (1 - 0.25) / (20 + 4 * 0)
            30.0,  # 10 + 0.8 * 800 * (1 - 0.125) / (20 + 4 * 2)
        ],
    ])
    result = pvsyst_cell(
        poa_global, 10, wind_speed=wind_speed, u_c=20.0, u_v=4.0,
        module_efficiency=efficiency, alpha_absorption=0.8,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
