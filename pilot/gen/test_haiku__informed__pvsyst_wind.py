# generated: haiku / informed / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


# Documented equation (Notes, label "pvsyst"):
#   T_C = T_a + alpha * E * (1 - eta_m) / (U_c + U_v * WS)
# The implementation computes U_c + U_v / WS. The wind-dependent tests below
# check the documented form and are expected to fail against the current code.


def test_default_arguments_match_freestanding_docstring_example():
    # heat = 1000 * 0.9 * (1 - 0.1) = 810
    # denom = U_c + U_v * WS = 29 + 0 * 1 = 29
    # rise = 810 / 29 = 27.931034482758620...
    # T_C = 10 + 27.931034... = 37.931034482758620...
    result = pvsyst_cell(1000, 10)
    assert result == pytest.approx(37.93103448275862, rel=1e-9)


def test_freestanding_coefficients():
    # heat = 1000 * 0.9 * 0.9 = 810
    # denom = 29
    # rise = 810 / 29 = 27.931034...
    # T_C = 10 + 27.931034... = 37.931034...
    result = pvsyst_cell(1000, 10, u_c=29.0, u_v=0.0)
    assert result == pytest.approx(10 + 810 / 29, rel=1e-9)


def test_insulated_coefficients():
    # heat = 810
    # denom = 15
    # rise = 810 / 15 = 54
    # T_C = 10 + 54 = 64
    result = pvsyst_cell(1000, 10, u_c=15.0, u_v=0.0)
    assert result == pytest.approx(64.0, rel=1e-9)


def test_semi_integrated_coefficients():
    # heat = 810
    # denom = 20
    # rise = 810 / 20 = 40.5
    # T_C = 10 + 40.5 = 50.5
    result = pvsyst_cell(1000, 10, u_c=20.0, u_v=0.0)
    assert result == pytest.approx(50.5, rel=1e-9)


def test_zero_irradiance_returns_ambient_temperature():
    # heat = 0 * 0.9 * 0.9 = 0
    # T_C = T_a + 0 / denom = 23.5
    result = pvsyst_cell(0.0, 23.5, u_c=29.0, u_v=0.0)
    assert result == pytest.approx(23.5, rel=1e-12)


def test_ambient_temperature_shifts_result_one_for_one():
    # heat = 810, denom = 29, rise = 810 / 29 = 27.931034...
    # T_C = -5 + 27.931034... = 22.931034...
    result = pvsyst_cell(1000, -5.0, u_c=29.0, u_v=0.0)
    assert result == pytest.approx(-5.0 + 810 / 29, rel=1e-9)


def test_module_efficiency_zero_uses_full_irradiance():
    # heat = 1000 * 1.0 * (1 - 0.0) = 1000
    # denom = 25
    # rise = 1000 / 25 = 40
    # T_C = 0 + 40 = 40
    result = pvsyst_cell(1000, 0.0, u_c=25.0, u_v=0.0,
                         module_efficiency=0.0, alpha_absorption=1.0)
    assert result == pytest.approx(40.0, rel=1e-9)


def test_module_efficiency_reduces_heat_input():
    # heat = 1000 * 1.0 * (1 - 0.2) = 800
    # denom = 25
    # rise = 800 / 25 = 32
    # T_C = 0 + 32 = 32
    result = pvsyst_cell(1000, 0.0, u_c=25.0, u_v=0.0,
                         module_efficiency=0.2, alpha_absorption=1.0)
    assert result == pytest.approx(32.0, rel=1e-9)


def test_absorption_coefficient_scales_heat_input():
    # heat = 800 * 0.5 * (1 - 0.2) = 320
    # denom = 10
    # rise = 320 / 10 = 32
    # T_C = 0 + 32 = 32
    result = pvsyst_cell(800, 0.0, u_c=10.0, u_v=0.0,
                         module_efficiency=0.2, alpha_absorption=0.5)
    assert result == pytest.approx(32.0, rel=1e-9)


def test_rise_is_linear_in_irradiance():
    # rise(1000) = 810 / 29
    # rise(500)  = 405 / 29
    # rise(1000) must equal 2 * rise(500)
    t_half = pvsyst_cell(500, 0.0, u_c=29.0, u_v=0.0)
    t_full = pvsyst_cell(1000, 0.0, u_c=29.0, u_v=0.0)
    assert t_full == pytest.approx(2 * t_half, rel=1e-9)
    assert t_half == pytest.approx(405 / 29, rel=1e-9)


def test_wind_term_uses_documented_form():
    # Documented: denom = U_c + U_v * WS = 20 + 2 * 5 = 30
    # heat = 1000 * 0.9 * 0.9 = 810
    # rise = 810 / 30 = 27
    # T_C = 20 + 27 = 47
    # Implementation computes denom = 20 + 2 / 5 = 20.4, giving about 59.706.
    result = pvsyst_cell(1000, 20.0, wind_speed=5.0, u_c=20.0, u_v=2.0)
    assert result == pytest.approx(47.0, rel=1e-9)


def test_zero_wind_speed_leaves_only_u_c_in_denominator():
    # Documented: denom = U_c + U_v * 0 = 20
    # heat = 810
    # rise = 810 / 20 = 40.5
    # T_C = 20 + 40.5 = 60.5
    # Implementation divides by wind_speed and raises ZeroDivisionError here.
    result = pvsyst_cell(1000, 20.0, wind_speed=0.0, u_c=20.0, u_v=2.0)
    assert result == pytest.approx(60.5, rel=1e-9)


def test_higher_wind_speed_lowers_cell_temperature_when_u_v_positive():
    # Documented, WS = 2: denom = 20 + 2 * 2 = 24, rise = 810 / 24 = 33.75, T_C = 53.75
    # Documented, WS = 8: denom = 20 + 2 * 8 = 36, rise = 810 / 36 = 22.5,  T_C = 42.5
    # Cooling by wind requires T_C(WS=8) < T_C(WS=2).
    t_low_wind = pvsyst_cell(1000, 20.0, wind_speed=2.0, u_c=20.0, u_v=2.0)
    t_high_wind = pvsyst_cell(1000, 20.0, wind_speed=8.0, u_c=20.0, u_v=2.0)
    assert t_low_wind == pytest.approx(53.75, rel=1e-9)
    assert t_high_wind == pytest.approx(42.5, rel=1e-9)
    assert t_high_wind < t_low_wind


def test_array_inputs_are_vectorised():
    # heat = poa * 0.81
    # denom = 29
    # rise = [0, 405/29, 810/29]
    # T_C = 10 + rise = [10, 10 + 405/29, 10 + 810/29]
    poa = np.array([0.0, 500.0, 1000.0])
    ta = np.full(3, 10.0)
    result = pvsyst_cell(poa, ta, u_c=29.0, u_v=0.0)
    expected = 10.0 + np.array([0.0, 405 / 29, 810 / 29])
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-9)
