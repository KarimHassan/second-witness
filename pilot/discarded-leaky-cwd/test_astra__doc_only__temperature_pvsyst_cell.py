# generated: astra / doc-only / temperature.pvsyst_cell
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_documented_example():
    expected = 37.93103448275862  # 10 + 0.9 * 1000 * (1 - 0.1) / 29
    assert pvsyst_cell(1000, 10) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 52.93103448275862),  # 25 + 0.9 * 1000 * 0.9 / 29
        (15.0, 79.0),  # 25 + 0.9 * 1000 * 0.9 / 15
        (20.0, 65.5),  # 25 + 0.9 * 1000 * 0.9 / 20
    ],
    ids=["freestanding", "insulated", "semi_integrated"],
)
def test_mounting_configurations(u_c, expected):
    actual = pvsyst_cell(1000, 25, u_c=u_c, u_v=0.0)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_default_wind_speed_with_nonzero_wind_loss():
    expected = 36.2  # 20 + 0.9 * 680 * (1 - 0.1) / (29 + 5 * 1)
    assert pvsyst_cell(680, 20, u_v=5.0) == pytest.approx(expected, rel=1e-12)


def test_efficiency_from_dc_power_and_module_area():
    dc_power = 360.0
    module_area = 2.0
    irradiance = 900.0
    efficiency = dc_power / (irradiance * module_area)  # 360 / (900 * 2) = 0.2
    actual = pvsyst_cell(
        irradiance,
        -5.0,
        wind_speed=2.5,
        u_c=18.0,
        u_v=3.0,
        module_efficiency=efficiency,
        alpha_absorption=0.85,
    )
    expected = 19.0  # -5 + 0.85 * 900 * (1 - 0.2) / (18 + 3 * 2.5)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "irradiance, efficiency, absorption, expected",
    [
        (0.0, 0.2, 0.8, -7.5),  # -7.5 + 0.8 * 0 * 0.8 / 25
        (800.0, 1.0, 0.8, -7.5),  # -7.5 + 0.8 * 800 * (1 - 1) / 25
        (800.0, 0.2, 0.0, -7.5),  # -7.5 + 0 * 800 * 0.8 / 25
        (800.0, 0.0, 0.8, 18.1),  # -7.5 + 0.8 * 800 * (1 - 0) / 25
        (800.0, 0.2, 1.0, 18.1),  # -7.5 + 1 * 800 * (1 - 0.2) / 25
    ],
    ids=[
        "zero-irradiance",
        "unit-efficiency",
        "zero-absorption",
        "zero-efficiency",
        "unit-absorption",
    ],
)
def test_heat_gain_limits(irradiance, efficiency, absorption, expected):
    actual = pvsyst_cell(
        irradiance,
        -7.5,
        wind_speed=2.0,
        u_c=19.0,
        u_v=3.0,  # 19 + 3 * 2 = 25
        module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    assert actual == pytest.approx(expected, rel=1e-12)


def test_wind_speed_with_default_zero_wind_loss():
    wind_speed = np.array([0.0, 1.0, 4.5, 12.0])
    actual = pvsyst_cell(580.0, 15.0, wind_speed=wind_speed)
    expected = np.full(4, 31.2)  # 15 + 0.9 * 580 * 0.9 / (29 + 0 * WS)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_wind_dependent_heat_loss():
    wind_speed = np.array([0.0, 1.0, 2.5, 5.0, 10.0])
    actual = pvsyst_cell(
        800.0,
        20.0,
        wind_speed=wind_speed,
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    # Absorbed heat flux = 0.8 * 800 * (1 - 0.25) = 480 W/m².
    expected = np.array([
        44.0,  # 20 + 480 / (20 + 4 * 0)
        40.0,  # 20 + 480 / (20 + 4 * 1)
        36.0,  # 20 + 480 / (20 + 4 * 2.5)
        32.0,  # 20 + 480 / (20 + 4 * 5)
        28.0,  # 20 + 480 / (20 + 4 * 10)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_elementwise_numeric_inputs():
    actual = pvsyst_cell(
        poa_global=np.array([0.0, 400.0, 750.0, 1000.0]),
        temp_air=np.array([-12.0, 0.0, 18.5, 35.0]),
        wind_speed=np.array([3.0, 0.0, 2.0, 5.0]),
        u_c=20.0,
        u_v=2.0,
        module_efficiency=np.array([0.1, 0.2, 0.25, 0.15]),
        alpha_absorption=np.array([0.9, 0.75, 0.8, 0.9]),
    )
    expected = np.array([
        -12.0,  # -12 + 0.9 * 0 * (1 - 0.1) / (20 + 2 * 3)
        12.0,  # 0 + 0.75 * 400 * (1 - 0.2) / (20 + 2 * 0)
        37.25,  # 18.5 + 0.8 * 750 * (1 - 0.25) / (20 + 2 * 2)
        60.5,  # 35 + 0.9 * 1000 * (1 - 0.15) / (20 + 2 * 5)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_broadcast_irradiance_and_wind_speed():
    actual = pvsyst_cell(
        poa_global=np.array([0.0, 500.0, 1000.0]),
        temp_air=np.array([[10.0], [25.0]]),
        wind_speed=np.array([[0.0], [4.0]]),
        u_c=20.0,
        u_v=3.0,
        module_efficiency=0.2,
        alpha_absorption=0.8,
    )
    expected = np.array([
        [
            10.0,  # 10 + 0.8 * 0 * 0.8 / (20 + 3 * 0)
            26.0,  # 10 + 0.8 * 500 * 0.8 / (20 + 3 * 0)
            42.0,  # 10 + 0.8 * 1000 * 0.8 / (20 + 3 * 0)
        ],
        [
            25.0,  # 25 + 0.8 * 0 * 0.8 / (20 + 3 * 4)
            35.0,  # 25 + 0.8 * 500 * 0.8 / (20 + 3 * 4)
            45.0,  # 25 + 0.8 * 1000 * 0.8 / (20 + 3 * 4)
        ],
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
