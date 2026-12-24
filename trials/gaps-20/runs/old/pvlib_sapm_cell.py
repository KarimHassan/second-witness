import numpy as np
import pytest

from pvlib.temperature import sapm_cell


def test_documented_example_open_rack_glass_glass():
    # Tm = 1000*exp(-3.47) + 10 = 31.117 + 10 = 41.117
    # Tc = 41.117 + (1000/1000)*3 = 44.117
    result = sapm_cell(1000, 10, 0, a=-3.47, b=-0.0594, deltaT=3)
    assert result == pytest.approx(44.11703066106086, abs=1e-9)


def test_close_mount_glass_glass_with_wind():
    # exponent = -2.98 + (-0.0471)*2 = -3.0742
    # Tm = 800*0.046227 + 25 = 61.981; Tc = 61.981 + 0.8*1 = 62.781
    expected = 800 * np.exp(-3.0742) + 25 + 0.8 * 1
    result = sapm_cell(800, 25, 2, a=-2.98, b=-0.0471, deltaT=1)
    assert result == pytest.approx(expected, abs=1e-9)
    assert result == pytest.approx(62.781, abs=2e-3)


def test_open_rack_glass_polymer_cold_air():
    # exponent = -3.56 + (-0.075)*5 = -3.935
    # Tm = 600*0.019546 - 5 = 6.728; Tc = 6.728 + 0.6*3 = 8.528
    expected = 600 * np.exp(-3.935) - 5 + 0.6 * 3
    result = sapm_cell(600, -5, 5, a=-3.56, b=-0.075, deltaT=3)
    assert result == pytest.approx(expected, abs=1e-9)
    assert result == pytest.approx(8.528, abs=2e-3)


def test_insulated_back_zero_delta_t_above_reference_irradiance():
    # exponent = -2.81 + (-0.0455)*1 = -2.8555
    # Tm = 1200*0.057527 + 35 = 104.032; Tc = Tm + 1.2*0 = 104.032
    expected = 1200 * np.exp(-2.8555) + 35
    result = sapm_cell(1200, 35, 1, a=-2.81, b=-0.0455, deltaT=0)
    assert result == pytest.approx(expected, abs=1e-9)
    assert result == pytest.approx(104.032, abs=3e-3)


def test_custom_reference_irradiance_affects_only_delta_t_term():
    # exponent = -3.47 + (-0.0594)*3 = -3.6482
    # Tm = 400*0.026038 + 20 = 30.415; Tc = 30.415 + (400/800)*3 = 31.915
    expected = 400 * np.exp(-3.6482) + 20 + 0.5 * 3
    result = sapm_cell(400, 20, 3, a=-3.47, b=-0.0594, deltaT=3,
                       irrad_ref=800)
    assert result == pytest.approx(expected, abs=1e-9)
    assert result == pytest.approx(31.915, abs=2e-3)


def test_zero_irradiance_returns_air_temperature():
    # Tm = 0*exp(...) + 12.5 = 12.5; Tc = 12.5 + 0*3 = 12.5
    result = sapm_cell(0, 12.5, 4, a=-3.47, b=-0.0594, deltaT=3)
    assert result == pytest.approx(12.5, abs=1e-12)


def test_array_inputs_are_evaluated_elementwise():
    poa = np.array([0.0, 500.0, 1000.0])
    temp_air = np.array([5.0, 15.0, 25.0])
    wind = np.array([0.0, 2.0, 10.0])
    expected = np.array([
        5.0,  # 0 + 5 + 0
        500 * np.exp(-3.5888) + 15 + 1.5,  # -3.47 - 0.0594*2 = -3.5888
        1000 * np.exp(-4.064) + 25 + 3.0,  # -3.47 - 0.0594*10 = -4.064
    ])
    result = sapm_cell(poa, temp_air, wind, a=-3.47, b=-0.0594, deltaT=3)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_scalar_weather_broadcasts_with_irradiance_array():
    poa = np.array([200.0, 900.0])
    # exponent = -3.56 - 0.075*4 = -3.86
    expected = np.array([
        200 * np.exp(-3.86) + 18 + 0.2 * 3,
        900 * np.exp(-3.86) + 18 + 0.9 * 3,
    ])
    result = sapm_cell(poa, 18, 4, a=-3.56, b=-0.075, deltaT=3)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)

# NOT SETTLED: Small negative poa_global (such as night-time sensor offsets) is not addressed; should it be used as is, as the equations imply, or clipped to zero?
