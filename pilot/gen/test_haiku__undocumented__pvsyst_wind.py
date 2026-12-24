# generated: haiku / undocumented / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_default_parameters_hand_computed_value():
    # heat input = 1000 * 0.9 * (1 - 0.1) = 810 W/m^2
    # loss factor = 29 + 0 / 1 = 29
    # cell temp = 20 + 810 / 29
    result = pvsyst_cell(1000.0, 20.0)
    assert result == pytest.approx(20.0 + 810.0 / 29.0, rel=1e-12)


def test_explicit_parameters_hand_computed_value():
    # heat input = 800 * 0.8 * 0.85 = 544
    # loss factor = 20 + 5 / 3 = 65/3
    # cell temp = 25 + 544 / (65/3) = 25 + 1632/65
    result = pvsyst_cell(
        800.0, 25.0, wind_speed=3.0, u_c=20.0, u_v=5.0,
        module_efficiency=0.15, alpha_absorption=0.8,
    )
    assert result == pytest.approx(25.0 + 1632.0 / 65.0, rel=1e-12)


def test_default_arguments_match_explicit_pvsyst_defaults():
    implicit = pvsyst_cell(600.0, 15.0)
    explicit = pvsyst_cell(
        600.0, 15.0, wind_speed=1.0, u_c=29.0, u_v=0.0,
        module_efficiency=0.1, alpha_absorption=0.9,
    )
    assert implicit == pytest.approx(explicit, rel=1e-12)


def test_zero_irradiance_returns_air_temperature():
    assert pvsyst_cell(0.0, 17.5) == pytest.approx(17.5, abs=1e-12)
    assert pvsyst_cell(0.0, -5.0) == pytest.approx(-5.0, abs=1e-12)


def test_cell_temperature_rise_is_nonnegative_for_nonnegative_irradiance():
    for poa in (0.0, 100.0, 500.0, 1200.0):
        for t_air in (-10.0, 0.0, 25.0, 40.0):
            assert pvsyst_cell(poa, t_air) >= t_air - 1e-12


def test_temperature_rise_is_linear_in_irradiance():
    t_air = 20.0
    rise_1 = pvsyst_cell(300.0, t_air) - t_air
    rise_2 = pvsyst_cell(600.0, t_air) - t_air
    rise_3 = pvsyst_cell(900.0, t_air) - t_air
    assert rise_2 == pytest.approx(2.0 * rise_1, rel=1e-12)
    assert rise_3 == pytest.approx(3.0 * rise_1, rel=1e-12)


def test_temperature_rise_is_independent_of_air_temperature_offset():
    rise_a = pvsyst_cell(700.0, 0.0) - 0.0
    rise_b = pvsyst_cell(700.0, 30.0) - 30.0
    assert rise_a == pytest.approx(rise_b, rel=1e-12)


def test_u_c_only_no_wind_dependence_when_u_v_is_zero():
    low_wind = pvsyst_cell(900.0, 20.0, wind_speed=1.0, u_v=0.0)
    high_wind = pvsyst_cell(900.0, 20.0, wind_speed=10.0, u_v=0.0)
    assert low_wind == pytest.approx(high_wind, rel=1e-12)


def test_higher_wind_speed_lowers_cell_temperature_when_u_v_positive():
    slow = pvsyst_cell(900.0, 20.0, wind_speed=1.0, u_v=1.2)
    fast = pvsyst_cell(900.0, 20.0, wind_speed=5.0, u_v=1.2)
    assert fast < slow


def test_wind_term_hand_computed_value():
    # loss factor = 29 + 1.2 / 2 = 29.6
    # heat input = 1000 * 0.9 * 0.9 = 810
    result = pvsyst_cell(1000.0, 20.0, wind_speed=2.0, u_v=1.2)
    assert result == pytest.approx(20.0 + 810.0 / 29.6, rel=1e-12)


def test_higher_u_c_lowers_temperature_rise():
    low_loss = pvsyst_cell(800.0, 20.0, u_c=20.0)
    high_loss = pvsyst_cell(800.0, 20.0, u_c=40.0)
    assert high_loss < low_loss


def test_temperature_rise_inversely_proportional_to_loss_factor():
    rise_a = pvsyst_cell(800.0, 0.0, u_c=20.0)
    rise_b = pvsyst_cell(800.0, 0.0, u_c=40.0)
    assert rise_a == pytest.approx(2.0 * rise_b, rel=1e-12)


def test_alpha_absorption_scales_temperature_rise_proportionally():
    rise_half = pvsyst_cell(1000.0, 0.0, alpha_absorption=0.4)
    rise_full = pvsyst_cell(1000.0, 0.0, alpha_absorption=0.8)
    assert rise_full == pytest.approx(2.0 * rise_half, rel=1e-12)


def test_higher_module_efficiency_lowers_temperature_rise():
    # rise is proportional to (1 - efficiency)
    rise_low_eff = pvsyst_cell(1000.0, 0.0, module_efficiency=0.10)
    rise_high_eff = pvsyst_cell(1000.0, 0.0, module_efficiency=0.20)
    expected_ratio = (1 - 0.20) / (1 - 0.10)
    assert rise_high_eff == pytest.approx(rise_low_eff * expected_ratio, rel=1e-12)


def test_module_efficiency_zero_gives_full_absorbed_heat():
    # heat input = 1000 * 0.9 * (1 - 0) = 900
    result = pvsyst_cell(1000.0, 10.0, module_efficiency=0.0)
    assert result == pytest.approx(10.0 + 900.0 / 29.0, rel=1e-12)


def test_array_inputs_match_elementwise_scalar_results():
    poa = np.array([0.0, 250.0, 500.0, 1000.0])
    t_air = np.array([10.0, 15.0, 20.0, 30.0])
    result = pvsyst_cell(poa, t_air, wind_speed=2.0, u_v=1.0)
    expected = np.array([
        pvsyst_cell(p, t, wind_speed=2.0, u_v=1.0)
        for p, t in zip(poa, t_air)
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_inputs_match_closed_form():
    poa = np.array([0.0, 500.0, 1000.0])
    t_air = np.array([10.0, 20.0, 30.0])
    result = pvsyst_cell(poa, t_air, wind_speed=2.0, u_v=1.0)
    expected = t_air + poa * 0.9 * 0.9 / (29.0 + 1.0 / 2.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_scalar_poa_with_array_air_temperature_broadcasts():
    t_air = np.array([0.0, 10.0, 20.0])
    result = pvsyst_cell(1000.0, t_air)
    expected = t_air + 810.0 / 29.0
    np.testing.assert_allclose(result, expected, rtol=1e-12)
