# generated: glm / doc-only / temperature.pvsyst_cell
"""Tests for pvlib.temperature.pvsyst_cell.

Expected values are computed directly from the documented PVsyst model:

    T_C = T_a + alpha * E * (1 - eta_m) / (U_c + U_v * WS)

with E the plane-of-array irradiance, T_a the ambient temperature, WS the wind
speed, U_c the combined heat loss factor, U_v its wind-dependent part, eta_m the
module efficiency and alpha the absorption coefficient.
"""

import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_default_parameters_match_documented_example():
    # T_C = 10 + 0.9 * 1000 * (1 - 0.1) / (29.0 + 0.0 * 1.0)
    #    = 10 + 810 / 29 = 37.93103448275862
    assert pvsyst_cell(1000, 10) == pytest.approx(37.93103448275862)


def test_explicit_default_arguments_match_defaults():
    # Same arithmetic as above, with every default passed explicitly.
    #    = 10 + 810 / 29 = 37.93103448275862
    assert pvsyst_cell(1000, 10, wind_speed=1.0, u_c=29.0, u_v=0.0,
                       module_efficiency=0.1,
                       alpha_absorption=0.9) == pytest.approx(37.93103448275862)


def test_matches_equation_with_non_default_inputs():
    # T_C = 25 + 0.9 * 800 * (1 - 0.1) / (29.0 + 0.0)
    #    = 25 + 648 / 29 = 25 + 22.344827586206897 = 47.344827586206897
    assert pvsyst_cell(800, 25) == pytest.approx(47.344827586206897)


def test_zero_irradiance_returns_air_temperature():
    # T_C = 15 + 0.9 * 0 * 0.9 / 29 = 15
    assert pvsyst_cell(0, 15) == pytest.approx(15.0)


def test_zero_irradiance_with_wind_and_custom_loss_factors():
    # numerator 0.9 * 0 * 0.9 = 0, so T_C = T_a = -5.5
    # (denominator 15.0 + 0.5 * 3.0 = 16.5 must not matter)
    assert pvsyst_cell(0, -5.5, wind_speed=3.0, u_c=15.0,
                       u_v=0.5) == pytest.approx(-5.5)


def test_insulated_mounting():
    # T_C = 10 + 0.9 * 1000 * 0.9 / (15.0 + 0.0 * 1.0)
    #    = 10 + 810 / 15 = 10 + 54 = 64
    assert pvsyst_cell(1000, 10, u_c=15.0, u_v=0.0) == pytest.approx(64.0)


def test_semi_integrated_mounting():
    # T_C = 10 + 810 / 20.0 = 10 + 40.5 = 50.5
    assert pvsyst_cell(1000, 10, u_c=20.0, u_v=0.0) == pytest.approx(50.5)


def test_freestanding_mounting_table_values():
    # T_C = 10 + 810 / 29.0 = 37.93103448275862
    assert pvsyst_cell(1000, 10, u_c=29.0, u_v=0.0) == pytest.approx(
        37.93103448275862)


def test_wind_loss_factor_adds_to_denominator():
    # T_C = 20 + 0.9 * 1000 * 0.9 / (29.0 + 0.5 * 2.0)
    #    = 20 + 810 / 30 = 20 + 27 = 47
    assert pvsyst_cell(1000, 20, wind_speed=2.0, u_v=0.5) == pytest.approx(47.0)


def test_default_wind_speed_is_one_meter_per_second():
    # With a nonzero u_v the default wind speed must be 1.0:
    # T_C = 10 + 810 / (29.0 + 0.5 * 1.0) = 10 + 810 / 29.5
    #    = 10 + 27.45762711864407 = 37.45762711864407
    expected = 37.45762711864407
    assert pvsyst_cell(1000, 10, u_v=0.5) == pytest.approx(expected)
    assert pvsyst_cell(1000, 10, u_v=0.5, wind_speed=1.0) == pytest.approx(
        expected)


def test_wind_speed_has_no_effect_when_u_v_is_zero():
    # u_v = 0 leaves the denominator at 29 regardless of WS:
    # T_C = 10 + 810 / 29 = 37.93103448275862 for both wind speeds
    assert pvsyst_cell(1000, 10, wind_speed=0.0) == pytest.approx(
        37.93103448275862)
    assert pvsyst_cell(1000, 10, wind_speed=7.5) == pytest.approx(
        37.93103448275862)


def test_cell_temperature_decreases_with_wind_speed():
    wind = np.array([0.0, 1.0, 2.0, 5.0])
    # T_C = 10 + 810 / (29.0 + 0.5 * WS), denominators 29, 29.5, 30, 31.5
    expected = 10.0 + 810.0 / (29.0 + 0.5 * wind)
    result = pvsyst_cell(1000, 10, wind_speed=wind, u_v=0.5)
    assert result == pytest.approx(expected)
    assert np.all(np.diff(result) < 0)


def test_module_efficiency_zero():
    # T_C = 10 + 0.9 * 1000 * (1 - 0.0) / 29 = 10 + 900 / 29
    #    = 10 + 31.03448275862069 = 41.03448275862069
    assert pvsyst_cell(1000, 10, module_efficiency=0.0) == pytest.approx(
        41.03448275862069)


def test_module_efficiency_reduces_heating():
    # T_C = 10 + 0.9 * 1000 * (1 - 0.2) / 29 = 10 + 720 / 29
    #    = 10 + 24.827586206896552 = 34.827586206896552
    assert pvsyst_cell(1000, 10, module_efficiency=0.2) == pytest.approx(
        34.827586206896552)


def test_fully_efficient_module_stays_at_air_temperature():
    # (1 - eta_m) = 0, so T_C = T_a = 30
    assert pvsyst_cell(1000, 30, module_efficiency=1.0) == pytest.approx(30.0)


def test_alpha_absorption_scales_heating():
    # T_C = 10 + 0.8 * 1000 * 0.9 / 29 = 10 + 720 / 29
    #    = 10 + 24.827586206896552 = 34.827586206896552
    assert pvsyst_cell(1000, 10, alpha_absorption=0.8) == pytest.approx(
        34.827586206896552)


def test_zero_absorption_returns_air_temperature():
    # alpha = 0, so T_C = T_a = 12.5
    assert pvsyst_cell(1000, 12.5, alpha_absorption=0.0) == pytest.approx(12.5)


def test_negative_air_temperature():
    # T_C = -10 + 0.9 * 500 * 0.9 / 29 = -10 + 405 / 29
    #    = -10 + 13.96551724137931 = 3.96551724137931
    assert pvsyst_cell(500, -10) == pytest.approx(3.96551724137931)


def test_temperature_rise_is_linear_in_irradiance():
    # rise(400) = 0.9 * 400 * 0.9 / 29 = 324 / 29 = 11.172413793103448
    # rise(800) = 648 / 29 = 22.344827586206897 = 2 * rise(400)
    low = pvsyst_cell(400, 10)
    high = pvsyst_cell(800, 10)
    assert low - 10 == pytest.approx(11.172413793103448)
    assert high - 10 == pytest.approx(2 * 11.172413793103448)
    assert high - 10 == pytest.approx(2 * (low - 10))


def test_array_input_is_elementwise():
    poa = np.array([0.0, 500.0, 1000.0])
    # T_C = 10 + 0.9 * poa * 0.9 / 29
    #     = [10, 10 + 405/29, 10 + 810/29]
    #     = [10, 23.96551724137931, 37.93103448275862]
    expected = np.array([10.0, 23.96551724137931, 37.93103448275862])
    result = pvsyst_cell(poa, 10.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    assert result == pytest.approx(expected)


def test_2d_array_shape_preserved():
    poa = np.array([[0.0, 1000.0], [500.0, 2000.0]])
    # T_C = 5 + 0.9 * poa * 0.9 / 29, elementwise
    expected = 5.0 + 0.9 * poa * 0.9 / 29.0
    result = pvsyst_cell(poa, 5.0)
    assert result.shape == (2, 2)
    assert result == pytest.approx(expected)


def test_broadcasting_poa_and_air_temperature():
    poa = np.array([1000.0, 1000.0])
    temp_air = np.array([0.0, 20.0])
    # T_C = [0 + 810/29, 20 + 810/29] = [27.93103448275862, 47.93103448275862]
    expected = np.array([27.93103448275862, 47.93103448275862])
    result = pvsyst_cell(poa, temp_air)
    assert result == pytest.approx(expected)


def test_scalar_input_returns_scalar():
    result = pvsyst_cell(1000, 10)
    assert np.ndim(result) == 0
    # sanity: value from the equation, 10 + 810/29
    assert result == pytest.approx(37.93103448275862)
