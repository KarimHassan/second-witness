# generated: astra / doc-only / pvsystem.pvwatts_dc
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


@pytest.mark.parametrize(
    "irradiance, temp_cell, pdc0, gamma_pdc, expected",
    [
        (1000, 25, 500, -0.004, 500.0),  # 1 * 500 * (1 - 0.004 * 0)
        (0, 45, 500, -0.004, 0.0),  # 0 * 500 * (1 - 0.004 * 20)
        (200, 25, 500, -0.004, 100.0),  # 0.2 * 500 * (1 - 0.004 * 0)
        (800, 50, 500, -0.004, 360.0),  # 0.8 * 500 * (1 - 0.004 * 25)
        (600, 5, 400, -0.005, 264.0),  # 0.6 * 400 * (1 + 0.005 * 20)
        (1200, 25, 500, -0.004, 600.0),  # 1.2 * 500 * (1 - 0.004 * 0)
        (1250, 45, 320, -0.003, 376.0),  # 1.25 * 320 * (1 - 0.003 * 20)
        (750, 65, 400, 0.0, 300.0),  # 0.75 * 400 * (1 + 0 * 40)
        (500, 45, 400, 0.002, 208.0),  # 0.5 * 400 * (1 + 0.002 * 20)
        (850, -15, 300, -0.004, 295.8),  # 0.85 * 300 * (1 + 0.004 * 40)
        (1000, 40, 0, -0.004, 0.0),  # 1 * 0 * (1 - 0.004 * 15)
        (12.5, 35, 400, -0.004, 4.8),  # 0.0125 * 400 * (1 - 0.004 * 10)
    ],
)
def test_pvwatts_dc_scalar(irradiance, temp_cell, pdc0, gamma_pdc, expected):
    actual = pvwatts_dc(irradiance, temp_cell, pdc0, gamma_pdc)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "temp_cell, temp_ref, expected",
    [
        (40, 40, 400.0),  # 0.8 * 500 * (1 - 0.004 * (40 - 40))
        (50, 30, 368.0),  # 0.8 * 500 * (1 - 0.004 * (50 - 30))
        (10, 35, 440.0),  # 0.8 * 500 * (1 - 0.004 * (10 - 35))
        (25, 0, 360.0),  # 0.8 * 500 * (1 - 0.004 * (25 - 0))
        (10, -10, 368.0),  # 0.8 * 500 * (1 - 0.004 * (10 - (-10)))
    ],
)
def test_pvwatts_dc_custom_reference_temperature(temp_cell, temp_ref, expected):
    actual = pvwatts_dc(800, temp_cell, 500, -0.004, temp_ref=temp_ref)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_pvwatts_dc_array_inputs():
    irradiance = np.array([0, 200, 500, 800, 1000, 1200])
    temp_cell = np.array([25, 15, 35, 50, 25, 45])
    expected = np.array([
        0.0,  # 0 * 500 * (1 - 0.004 * 0)
        104.0,  # 0.2 * 500 * (1 + 0.004 * 10)
        240.0,  # 0.5 * 500 * (1 - 0.004 * 10)
        360.0,  # 0.8 * 500 * (1 - 0.004 * 25)
        500.0,  # 1 * 500 * (1 - 0.004 * 0)
        552.0,  # 1.2 * 500 * (1 - 0.004 * 20)
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500, -0.004)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_broadcast_irradiance_and_temperature():
    irradiance = np.array([[200.0], [1000.0]])
    temp_cell = np.array([5.0, 25.0, 45.0])
    expected = np.array([
        [
            108.0,  # 0.2 * 500 * (1 + 0.004 * 20)
            100.0,  # 0.2 * 500 * (1 - 0.004 * 0)
            92.0,  # 0.2 * 500 * (1 - 0.004 * 20)
        ],
        [
            540.0,  # 1 * 500 * (1 + 0.004 * 20)
            500.0,  # 1 * 500 * (1 - 0.004 * 0)
            460.0,  # 1 * 500 * (1 - 0.004 * 20)
        ],
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500, -0.004)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cap_adjustment", [False, True])
@pytest.mark.parametrize(
    "pdc0, k, expected",
    [
        (500, 0.01, 95.0),  # (0.2 - 0.01) * 500
        (400, 0.025, 70.0),  # (0.2 - 0.025) * 400
        (320, 0.005, 62.4),  # (0.2 - 0.005) * 320
        (500, 0.0, 100.0),  # (0.2 - 0) * 500
        (500, -0.01, 105.0),  # (0.2 - (-0.01)) * 500
    ],
)
def test_pvwatts_dc_adjustment_at_200(pdc0, k, expected, cap_adjustment):
    actual = pvwatts_dc(
        200, 25, pdc0, -0.004, k=k, cap_adjustment=cap_adjustment
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("cap_adjustment", [False, True])
@pytest.mark.parametrize("k", [0.01, 0.025, -0.01])
def test_pvwatts_dc_adjustment_preserves_rated_power(k, cap_adjustment):
    expected = 500.0  # 1 * 500 * (1 - 0.004 * 0) at reference conditions
    actual = pvwatts_dc(
        1000, 25, 500, -0.004, k=k, cap_adjustment=cap_adjustment
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("k", [None, 0.0])
@pytest.mark.parametrize("cap_adjustment", [False, True])
def test_pvwatts_dc_without_irradiance_correction(k, cap_adjustment):
    irradiance = np.array([0.0, 100.0, 200.0, 750.0, 1000.0, 1250.0])
    expected = np.array([
        0.0,  # 0 * 400 * (1 - 0.005 * 20)
        36.0,  # 0.1 * 400 * (1 - 0.005 * 20)
        72.0,  # 0.2 * 400 * (1 - 0.005 * 20)
        270.0,  # 0.75 * 400 * (1 - 0.005 * 20)
        360.0,  # 1 * 400 * (1 - 0.005 * 20)
        450.0,  # 1.25 * 400 * (1 - 0.005 * 20)
    ])
    actual = pvwatts_dc(
        irradiance, 45, 400, -0.005, k=k, cap_adjustment=cap_adjustment
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("k", [0.01, 0.025, -0.01])
def test_pvwatts_dc_capped_adjustment_above_1000(k):
    irradiance = np.array([1000.0, 1001.0, 1100.0, 1250.0, 1500.0])
    expected = np.array([
        460.0,  # 1 * 500 * (1 - 0.004 * 20)
        460.46,  # 1.001 * 500 * (1 - 0.004 * 20)
        506.0,  # 1.1 * 500 * (1 - 0.004 * 20)
        575.0,  # 1.25 * 500 * (1 - 0.004 * 20)
        690.0,  # 1.5 * 500 * (1 - 0.004 * 20)
    ])
    actual = pvwatts_dc(
        irradiance, 45, 500, -0.004, k=k, cap_adjustment=True
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_capped_adjustment_across_threshold():
    irradiance = np.array([200.0, 1000.0, 1200.0])
    expected = np.array([
        95.0,  # (0.2 - 0.01) * 500
        500.0,  # 1 * 500 * (1 - 0.004 * 0)
        600.0,  # 1.2 * 500 * (1 - 0.004 * 0)
    ])
    actual = pvwatts_dc(
        irradiance, 25, 500, -0.004, k=0.01, cap_adjustment=True
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pvwatts_dc_positive_k_increases_uncapped_power_above_1000():
    irradiance = np.array([1100.0, 1200.0, 1500.0])
    unadjusted = np.array([
        550.0,  # 1.1 * 500 * (1 - 0.004 * 0)
        600.0,  # 1.2 * 500 * (1 - 0.004 * 0)
        750.0,  # 1.5 * 500 * (1 - 0.004 * 0)
    ])
    actual = pvwatts_dc(irradiance, 25, 500, -0.004, k=0.01)
    assert np.all(np.isfinite(actual))
    assert np.all(actual > unadjusted)
