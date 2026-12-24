# generated: haiku / informed / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


# Documented model (Notes, eq. pvsyst):
#   T_C = T_a + alpha * E * (1 - eta_m) / (U_c + U_v * WS)


def test_docstring_example_freestanding_explicit():
    # alpha=0.9, E=1000, eta_m=0.1, U_c=29, U_v=0, T_a=10
    # numerator = 0.9 * 1000 * (1 - 0.1) = 810
    # dT = 810 / 29 = 27.931034482758620
    # T_C = 10 + 27.931034482758620 = 37.931034482758620
    result = pvsyst_cell(1000, 10.0, u_c=29.0, u_v=0.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(37.93103448275862, rel=1e-12)


def test_defaults_match_freestanding_documented_value():
    # Function defaults: WS=1, U_c=29, U_v=0, eta_m=0.1, alpha=0.9
    # numerator = 0.9 * 1000 * 0.9 = 810; dT = 810/29 = 27.931034482758620
    # T_C = 10 + 27.931034482758620 = 37.931034482758620
    assert pvsyst_cell(1000, 10.0) == pytest.approx(37.93103448275862, rel=1e-12)


def test_zero_irradiance_gives_ambient_temperature():
    # E=0 -> numerator = 0 -> dT = 0 -> T_C = T_a = 25.0
    assert pvsyst_cell(0.0, 25.0) == pytest.approx(25.0, abs=1e-12)


def test_zero_absorption_gives_ambient_temperature():
    # alpha=0 -> numerator = 0 -> T_C = T_a = 25.0
    result = pvsyst_cell(1000.0, 25.0, alpha_absorption=0.0)
    assert result == pytest.approx(25.0, abs=1e-12)


def test_zero_module_efficiency_no_electrical_offset():
    # alpha=1, eta_m=0 -> numerator = 1000 * 1 * (1 - 0) = 1000
    # U_c=29, U_v=0 -> dT = 1000 / 29 = 34.48275862068966
    # T_C = 20 + 34.48275862068966 = 54.48275862068966
    result = pvsyst_cell(1000.0, 20.0, module_efficiency=0.0, alpha_absorption=1.0)
    assert result == pytest.approx(54.48275862068966, rel=1e-12)


def test_module_efficiency_reduces_cell_temperature_rise():
    # alpha=1, E=1000, U_c=20, U_v=0, T_a=0, eta_m=0.2
    # numerator = 1000 * 1 * (1 - 0.2) = 800
    # dT = 800 / 20 = 40.0 -> T_C = 40.0
    # (Current implementation uses (1 + eta_m) and gives 1000*1.2/20 = 60.0.)
    result = pvsyst_cell(1000.0, 0.0, u_c=20.0, u_v=0.0,
                         module_efficiency=0.2, alpha_absorption=1.0)
    assert result == pytest.approx(40.0, rel=1e-12)


def test_wind_term_with_documented_equation():
    # alpha=1, eta_m=0, E=1000, T_a=25, WS=2, U_c=20, U_v=5
    # denominator = 20 + 5 * 2 = 30
    # numerator = 1000 * 1 * 1 = 1000
    # dT = 1000 / 30 = 33.333333333333336
    # T_C = 25 + 33.333333333333336 = 58.333333333333336
    result = pvsyst_cell(1000.0, 25.0, wind_speed=2.0, u_c=20.0, u_v=5.0,
                         module_efficiency=0.0, alpha_absorption=1.0)
    assert result == pytest.approx(58.333333333333336, rel=1e-12)


def test_wind_speed_ignored_when_u_v_zero():
    # U_v=0 -> denominator = U_c = 29 for any WS
    # numerator = 800 * 0.9 * 0.9 = 648; dT = 648 / 29 = 22.344827586206897
    # T_C = 15 + 22.344827586206897 = 37.344827586206897
    calm = pvsyst_cell(800.0, 15.0, wind_speed=0.0, u_v=0.0)
    windy = pvsyst_cell(800.0, 15.0, wind_speed=12.0, u_v=0.0)
    assert calm == pytest.approx(windy, rel=1e-12)
    assert calm == pytest.approx(37.344827586206897, rel=1e-12)


def test_higher_wind_lowers_cell_temperature_when_u_v_positive():
    # E=900, T_a=20, U_c=29, U_v=1, alpha=0.9, eta_m=0.1
    # numerator = 900 * 0.9 * 0.9 = 729 ... (see below for exact values)
    # Use alpha=0.9, eta_m=0.1: numerator = 810
    # WS=5: denominator = 29 + 5 = 34; dT = 810 / 34 = 23.823529411764707; T_C = 43.823529411764707
    # WS=1: denominator = 29 + 1 = 30; dT = 810 / 30 = 27.0; T_C = 47.0
    cool = pvsyst_cell(1000.0, 20.0, wind_speed=5.0, u_c=29.0, u_v=1.0)
    hot = pvsyst_cell(1000.0, 20.0, wind_speed=1.0, u_c=29.0, u_v=1.0)
    assert cool == pytest.approx(43.823529411764707, rel=1e-12)
    assert hot == pytest.approx(47.0, rel=1e-12)
    assert cool < hot


def test_alpha_scales_temperature_rise_linearly():
    # eta_m=0, U_c=29, U_v=0, T_a=0, E=1000
    # alpha=1.0: dT = 1000 / 29 = 34.48275862068966
    # alpha=0.5: dT = 500 / 29 = 17.24137931034483
    full = pvsyst_cell(1000.0, 0.0, module_efficiency=0.0, alpha_absorption=1.0)
    half = pvsyst_cell(1000.0, 0.0, module_efficiency=0.0, alpha_absorption=0.5)
    assert full == pytest.approx(34.48275862068966, rel=1e-12)
    assert half == pytest.approx(17.24137931034483, rel=1e-12)


def test_temperature_rise_linear_in_irradiance():
    # T_a=0, defaults: alpha=0.9, eta_m=0.1, U_c=29 -> dT = E * 0.81 / 29
    # E=400: 324 / 29 = 11.172413793103448
    # E=800: 648 / 29 = 22.344827586206897
    low = pvsyst_cell(400.0, 0.0)
    high = pvsyst_cell(800.0, 0.0)
    assert low == pytest.approx(11.172413793103448, rel=1e-12)
    assert high == pytest.approx(22.344827586206897, rel=1e-12)
    assert high == pytest.approx(2 * low, rel=1e-12)


def test_ambient_temperature_is_additive_offset():
    # Changing T_a by 13.5 shifts T_C by exactly 13.5
    base = pvsyst_cell(700.0, 0.0)
    shifted = pvsyst_cell(700.0, 13.5)
    assert shifted - base == pytest.approx(13.5, rel=1e-12)


def test_documented_insulated_parameters():
    # Mounting "insulated": U_c=15, U_v=0; E=1000, T_a=20, alpha=0.9, eta_m=0.1
    # numerator = 810; dT = 810 / 15 = 54.0; T_C = 20 + 54.0 = 74.0
    result = pvsyst_cell(1000.0, 20.0, u_c=15.0, u_v=0.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(74.0, rel=1e-12)


def test_documented_semi_integrated_parameters():
    # Mounting "semi_integrated": U_c=20, U_v=0; E=1000, T_a=20, alpha=0.9, eta_m=0.1
    # numerator = 810; dT = 810 / 20 = 40.5; T_C = 20 + 40.5 = 60.5
    result = pvsyst_cell(1000.0, 20.0, u_c=20.0, u_v=0.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(60.5, rel=1e-12)


def test_general_case_full_equation():
    # E=850, T_a=-5, WS=3.5, U_c=15, U_v=1.2, eta_m=0.18, alpha=0.95
    # denominator = 15 + 1.2 * 3.5 = 19.2
    # numerator = 0.95 * 850 * (1 - 0.18) = 807.5 * 0.82 = 662.15
    # dT = 662.15 / 19.2 = 34.48697916666667
    # T_C = -5 + 34.48697916666667 = 29.48697916666667
    result = pvsyst_cell(850.0, -5.0, wind_speed=3.5, u_c=15.0, u_v=1.2,
                         module_efficiency=0.18, alpha_absorption=0.95)
    assert result == pytest.approx(29.48697916666667, rel=1e-12)


def test_array_inputs_are_elementwise():
    # T_a=10, defaults: dT = E * 0.81 / 29
    # E=0:    dT = 0;                 T_C = 10
    # E=500:  dT = 405 / 29 = 13.96551724137931;  T_C = 23.96551724137931
    # E=1000: dT = 810 / 29 = 27.93103448275862;  T_C = 37.93103448275862
    poa = np.array([0.0, 500.0, 1000.0])
    result = pvsyst_cell(poa, 10.0)
    expected = np.array([10.0, 10.0 + 405.0 / 29.0, 10.0 + 810.0 / 29.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_output_shape_matches_irradiance_shape():
    poa = np.linspace(0.0, 1000.0, 11)
    result = np.asarray(pvsyst_cell(poa, 15.0))
    assert result.shape == poa.shape
