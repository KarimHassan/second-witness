# generated: astra / informed / pvwatts-scale
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


@pytest.mark.parametrize(
    "irradiance, temp_cell, pdc0, gamma_pdc, expected",
    [
        (1000, 25, 500, -0.004, 500.0),  # 1000/1000 * 500 * 1
        (0, 25, 500, -0.004, 0.0),  # 0/1000 * 500 * 1
        (200, 25, 500, -0.004, 100.0),  # 200/1000 * 500 * 1
        (800, 45, 500, -0.004, 368.0),  # 0.8 * 500 * (1 - 0.004 * 20)
        (600, 5, 400, -0.005, 264.0),  # 0.6 * 400 * (1 + 0.005 * 20)
        (1200, 25, 500, -0.004, 600.0),  # 1.2 * 500 * 1
        (750, 65, 320, 0.0, 240.0),  # 0.75 * 320 * (1 + 0 * 40)
        (500, 35, 400, 0.002, 204.0),  # 0.5 * 400 * (1 + 0.002 * 10)
        (900, 40, 0, -0.004, 0.0),  # 0.9 * 0 * (1 - 0.004 * 15)
    ],
)
def test_pvwatts_dc_base_model(irradiance, temp_cell, pdc0, gamma_pdc, expected):
    actual = pvwatts_dc(irradiance, temp_cell, pdc0, gamma_pdc)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, temp_ref, expected",
    [
        (35, 35, 400.0),  # 0.8 * 500 * (1 - 0.004 * 0)
        (45, 35, 384.0),  # 0.8 * 500 * (1 - 0.004 * 10)
        (15, 35, 432.0),  # 0.8 * 500 * (1 + 0.004 * 20)
        (25, 0, 360.0),  # 0.8 * 500 * (1 - 0.004 * 25)
    ],
)
def test_pvwatts_dc_custom_reference_temperature(temp_cell, temp_ref, expected):
    actual = pvwatts_dc(800, temp_cell, 500, -0.004, temp_ref=temp_ref)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0.0),  # 0 * 500 - 500 * 0.01 * (1 - 1**4)
        (50, 21.58203125),  # 0.05 * 500 - 5 * (1 - 0.75**4)
        (100, 45.3125),  # 0.1 * 500 - 5 * (1 - 0.5**4)
        (150, 70.01953125),  # 0.15 * 500 - 5 * (1 - 0.25**4)
        (200, 95.0),  # 0.2 * 500 - 0.01 * 500
        (400, 196.25),  # 0.4 * 500 - 5 * (1000 - 400)/800
        (600, 297.5),  # 0.6 * 500 - 5 * (1000 - 600)/800
        (800, 398.75),  # 0.8 * 500 - 5 * (1000 - 800)/800
        (1000, 500.0),  # 1 * 500 - 5 * (1000 - 1000)/800
        (1200, 601.25),  # 1.2 * 500 - 5 * (1000 - 1200)/800
    ],
)
def test_pvwatts_dc_marion_adjustment(irradiance, expected):
    actual = pvwatts_dc(irradiance, 25, 500, -0.004, k=0.01)
    assert np.isscalar(actual)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "pdc0, k, expected",
    [
        (500, 0.01, 95.0),  # (0.2 - 0.01) * 500
        (400, 0.025, 70.0),  # (0.2 - 0.025) * 400
        (350, 0.0, 70.0),  # (0.2 - 0) * 350
        (500, -0.01, 105.0),  # (0.2 + 0.01) * 500
    ],
)
def test_pvwatts_dc_k_definition_at_200(pdc0, k, expected):
    actual = pvwatts_dc(200, 25, pdc0, -0.004, k=k)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (100, 45.3125),  # 0.1 * 500 - 5 * (1 - 0.5**4)
        (200, 95.0),  # 0.2 * 500 - 5
        (600, 297.5),  # 0.6 * 500 - 5 * 400/800
        (999, 499.49375),  # 0.999 * 500 - 5 * 1/800
        (1000, 500.0),  # 1 * 500 - 0
        (1001, 500.5),  # 1.001 * 500 - 0
        (1200, 600.0),  # 1.2 * 500 - 0
    ],
)
def test_pvwatts_dc_capped_adjustment(irradiance, expected):
    actual = pvwatts_dc(
        irradiance, 25, 500, -0.004, k=0.01, cap_adjustment=True
    )
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, temp_cell, temp_ref, expected",
    [
        (100, 45, 25, 41.3125),  # 0.1 * 500 * 0.92 - 5 * (1 - 0.5**4)
        (200, 45, 25, 87.0),  # 0.2 * 500 * 0.92 - 5
        (600, 5, 25, 321.5),  # 0.6 * 500 * 1.08 - 5 * 400/800
        (800, 45, 35, 382.75),  # 0.8 * 500 * 0.96 - 5 * 200/800
        (1200, 45, 25, 553.25),  # 1.2 * 500 * 0.92 + 5 * 200/800
    ],
)
def test_pvwatts_dc_temperature_and_adjustment(
    irradiance, temp_cell, temp_ref, expected
):
    actual = pvwatts_dc(
        irradiance, temp_cell, 500, -0.004, temp_ref=temp_ref, k=0.01
    )
    assert actual == pytest.approx(expected)


def test_pvwatts_dc_negative_adjusted_power_is_clipped():
    actual = pvwatts_dc(100, 25, 500, -0.004, k=0.12)
    expected = 0.0  # max(0, 0.1 * 500 - 500 * 0.12 * (1 - 0.5**4))
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("k", [None, 0.0])
@pytest.mark.parametrize("cap_adjustment", [False, True])
def test_pvwatts_dc_no_effective_adjustment(k, cap_adjustment):
    irradiance = np.array([0, 100, 200, 800, 1000, 1200])
    expected = np.array([
        0.0,  # 0 * 500 * 0.96
        48.0,  # 0.1 * 500 * 0.96
        96.0,  # 0.2 * 500 * 0.96
        384.0,  # 0.8 * 500 * 0.96
        480.0,  # 1 * 500 * 0.96
        576.0,  # 1.2 * 500 * 0.96
    ])
    actual = pvwatts_dc(
        irradiance, 35, 500, -0.004, k=k, cap_adjustment=cap_adjustment
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_array_inputs():
    irradiance = np.array([0, 200, 500, 800, 1000, 1200])
    temp_cell = np.array([10, 25, 45, 5, 35, 25])
    expected = np.array([
        0.0,  # 0 * 500 * 1.06
        100.0,  # 0.2 * 500 * 1
        230.0,  # 0.5 * 500 * 0.92
        432.0,  # 0.8 * 500 * 1.08
        480.0,  # 1 * 500 * 0.96
        600.0,  # 1.2 * 500 * 1
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500, -0.004)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_broadcast_temperature_with_capped_adjustment():
    irradiance = np.array([100, 600, 1200])
    temp_cell = np.array([[25], [45]])
    expected = np.array([
        [
            45.3125,  # 0.1 * 500 - 5 * (1 - 0.5**4)
            297.5,  # 0.6 * 500 - 5 * 400/800
            600.0,  # 1.2 * 500 - 0
        ],
        [
            41.3125,  # 0.1 * 500 * 0.92 - 5 * (1 - 0.5**4)
            273.5,  # 0.6 * 500 * 0.92 - 5 * 400/800
            552.0,  # 1.2 * 500 * 0.92 - 0
        ],
    ])
    actual = pvwatts_dc(
        irradiance, temp_cell, 500, -0.004, k=0.01, cap_adjustment=True
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
