# generated: astra / informed / pvwatts-gamma
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


@pytest.mark.parametrize(
    "irradiance, temp_cell, pdc0, gamma_pdc, expected",
    [
        (1000, 25, 500, -0.004, 500.0),  # 1.0 * 500 * (1 - 0.004 * (25 - 25))
        (1000, 50, 500, -0.004, 450.0),  # 1.0 * 500 * (1 - 0.004 * (50 - 25))
        (1000, 0, 500, -0.004, 550.0),  # 1.0 * 500 * (1 - 0.004 * (0 - 25))
        (800, 45, 400, -0.005, 288.0),  # 0.8 * 400 * (1 - 0.005 * (45 - 25))
        (200, 25, 500, -0.004, 100.0),  # 0.2 * 500 * (1 - 0.004 * (25 - 25))
        (1200, 25, 500, -0.004, 600.0),  # 1.2 * 500 * (1 - 0.004 * (25 - 25))
        (0, 45, 500, -0.004, 0.0),  # 0 * 500 * (1 - 0.004 * (45 - 25))
        (750, 60, 400, 0.0, 300.0),  # 0.75 * 400 * (1 + 0 * (60 - 25))
        (500, -15, 300, -0.003, 168.0),  # 0.5 * 300 * (1 - 0.003 * (-15 - 25))
        (1000, 35, 500, 0.002, 510.0),  # 1.0 * 500 * (1 + 0.002 * (35 - 25))
    ],
)
def test_pvwatts_dc_documented_equation(
    irradiance, temp_cell, pdc0, gamma_pdc, expected
):
    actual = pvwatts_dc(irradiance, temp_cell, pdc0, gamma_pdc)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "temp_cell, temp_ref, expected",
    [
        (20, 20, 400.0),  # 0.8 * 500 * (1 - 0.004 * (20 - 20))
        (40, 20, 368.0),  # 0.8 * 500 * (1 - 0.004 * (40 - 20))
        (10, 30, 432.0),  # 0.8 * 500 * (1 - 0.004 * (10 - 30))
        (25, 0, 360.0),  # 0.8 * 500 * (1 - 0.004 * (25 - 0))
        (-5, -10, 392.0),  # 0.8 * 500 * (1 - 0.004 * (-5 - (-10)))
    ],
)
def test_pvwatts_dc_custom_reference_temperature(temp_cell, temp_ref, expected):
    actual = pvwatts_dc(800, temp_cell, 500, -0.004, temp_ref=temp_ref)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_pvwatts_dc_vectorized_inputs():
    irradiance = np.array([0, 200, 500, 800, 1000, 1200], dtype=float)
    temp_cell = np.array([25, 35, 15, 50, 25, 0], dtype=float)
    expected = np.array([
        0.0,  # 0 * 500 * (1 - 0.004 * (25 - 25))
        96.0,  # 0.2 * 500 * (1 - 0.004 * (35 - 25))
        260.0,  # 0.5 * 500 * (1 - 0.004 * (15 - 25))
        360.0,  # 0.8 * 500 * (1 - 0.004 * (50 - 25))
        500.0,  # 1.0 * 500 * (1 - 0.004 * (25 - 25))
        660.0,  # 1.2 * 500 * (1 - 0.004 * (0 - 25))
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500, -0.004)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_broadcasting():
    irradiance = np.array([[500.0], [1000.0]])
    temp_cell = np.array([0.0, 25.0, 50.0])
    expected = np.array([
        [
            275.0,  # 0.5 * 500 * (1 - 0.004 * (0 - 25))
            250.0,  # 0.5 * 500 * (1 - 0.004 * (25 - 25))
            225.0,  # 0.5 * 500 * (1 - 0.004 * (50 - 25))
        ],
        [
            550.0,  # 1.0 * 500 * (1 - 0.004 * (0 - 25))
            500.0,  # 1.0 * 500 * (1 - 0.004 * (25 - 25))
            450.0,  # 1.0 * 500 * (1 - 0.004 * (50 - 25))
        ],
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500, -0.004)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "pdc0, k, expected",
    [
        (500, 0.01, 95.0),  # 0.2 * 500 - 0.01 * 500
        (400, 0.02, 72.0),  # 0.2 * 400 - 0.02 * 400
        (300, 0.005, 58.5),  # 0.2 * 300 - 0.005 * 300
        (500, 0.0, 100.0),  # 0.2 * 500 - 0 * 500
        (500, -0.01, 105.0),  # 0.2 * 500 - (-0.01) * 500
    ],
)
def test_pvwatts_dc_k_definition_at_200(pdc0, k, expected):
    actual = pvwatts_dc(200, 25, pdc0, -0.004, k=k)
    assert np.isscalar(actual)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0.0),  # 0 - 5 * (1 - (1 - 0 / 200)**4)
        (50, 21.58203125),  # 25 - 5 * (1 - (1 - 50 / 200)**4)
        (100, 45.3125),  # 50 - 5 * (1 - (1 - 100 / 200)**4)
        (150, 70.01953125),  # 75 - 5 * (1 - (1 - 150 / 200)**4)
        (200, 95.0),  # 100 - 5 * (1 - (1 - 200 / 200)**4)
        (400, 196.25),  # 200 - 5 * (1000 - 400) / 800
        (600, 297.5),  # 300 - 5 * (1000 - 600) / 800
        (800, 398.75),  # 400 - 5 * (1000 - 800) / 800
        (1000, 500.0),  # 500 - 5 * (1000 - 1000) / 800
        (1200, 601.25),  # 600 - 5 * (1000 - 1200) / 800
    ],
)
def test_pvwatts_dc_marion_adjustment(irradiance, expected):
    # At gamma_pdc = 0, unadjusted power is irradiance * 500 / 1000.
    # The adjustment scale is k * pdc0 = 0.01 * 500 = 5 W.
    actual = pvwatts_dc(irradiance, 25, 500, 0.0, k=0.01)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_pvwatts_dc_capped_adjustment():
    irradiance = np.array([100, 200, 600, 1000, 1200, 1400], dtype=float)
    expected = np.array([
        45.3125,  # 50 - 5 * (1 - (1 - 100 / 200)**4)
        95.0,  # 100 - 5 * (1 - (1 - 200 / 200)**4)
        297.5,  # 300 - 5 * (1000 - 600) / 800
        500.0,  # 1.0 * 500 - 0
        600.0,  # 1.2 * 500 - 0
        700.0,  # 1.4 * 500 - 0
    ])
    actual = pvwatts_dc(
        irradiance, 25, 500, 0.0, k=0.01, cap_adjustment=True
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "irradiance, temp_cell, cap_adjustment, expected",
    [
        (200, 50, False, 85.0),  # 0.2 * 500 * (1 - 0.004 * (50 - 25)) - 5
        (200, 0, True, 105.0),  # 0.2 * 500 * (1 - 0.004 * (0 - 25)) - 5
        (600, 50, False, 267.5),  # 0.6 * 500 * (1 - 0.004 * (50 - 25)) - 2.5
        (1000, 50, True, 450.0),  # 1.0 * 500 * (1 - 0.004 * (50 - 25)) - 0
        (1200, 50, False, 541.25),  # 1.2 * 500 * (1 - 0.004 * (50 - 25)) + 1.25
        (1200, 50, True, 540.0),  # 1.2 * 500 * (1 - 0.004 * (50 - 25)) - 0
    ],
)
def test_pvwatts_dc_temperature_with_adjustment(
    irradiance, temp_cell, cap_adjustment, expected
):
    actual = pvwatts_dc(
        irradiance, temp_cell, 500, -0.004,
        k=0.01, cap_adjustment=cap_adjustment,
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("cap_adjustment", [False, True])
def test_pvwatts_dc_zero_k(cap_adjustment):
    irradiance = np.array([100.0, 200.0, 1000.0, 1200.0])
    expected = np.array([
        45.0,  # 0.1 * 500 * (1 - 0.004 * (50 - 25)) - 0
        90.0,  # 0.2 * 500 * (1 - 0.004 * (50 - 25)) - 0
        450.0,  # 1.0 * 500 * (1 - 0.004 * (50 - 25)) - 0
        540.0,  # 1.2 * 500 * (1 - 0.004 * (50 - 25)) - 0
    ])
    actual = pvwatts_dc(
        irradiance, 50, 500, -0.004,
        k=0.0, cap_adjustment=cap_adjustment,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
