# generated: haiku / code-visible / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def _reference(poa_global, temp_air, wind_speed, u_c, u_v, module_efficiency, alpha_absorption):
    # Reference implementation of the documented model:
    # T_C = T_a + alpha * E * (1 - eta_m) / (U_c + U_v * WS)
    return temp_air + (alpha_absorption * poa_global * (1 - module_efficiency)) / (
        u_c + u_v * wind_speed
    )


def test_docstring_example_value():
    assert pvsyst_cell(1000, 10) == pytest.approx(37.93103448275862, rel=1e-12)


def test_default_parameters_match_reference_formula():
    expected = _reference(1000, 10, 1.0, 29.0, 0.0, 0.1, 0.9)
    assert pvsyst_cell(1000, 10) == pytest.approx(expected, rel=1e-12)


def test_hand_computed_all_parameters():
    # 25 + 0.8 * 800 * 0.85 / (20 + 5 * 2) = 25 + 544 / 30
    result = pvsyst_cell(
        800, 25, wind_speed=2, u_c=20, u_v=5,
        module_efficiency=0.15, alpha_absorption=0.8,
    )
    assert result == pytest.approx(25 + 544 / 30, rel=1e-12)


def test_module_efficiency_term_is_one_minus_eta():
    # With alpha=1, eta=0.25, E=1000, U_c=10, T_a=0: T = 1000 * 0.75 / 10 = 75
    result = pvsyst_cell(1000, 0, u_c=10, module_efficiency=0.25, alpha_absorption=1.0)
    assert result == pytest.approx(75.0, rel=1e-12)


def test_higher_module_efficiency_lowers_cell_temperature():
    cooler = pvsyst_cell(1000, 20, module_efficiency=0.2)
    hotter = pvsyst_cell(1000, 20, module_efficiency=0.1)
    assert cooler < hotter


def test_zero_efficiency_uses_full_absorbed_power():
    # alpha=1, eta=0, E=500, U_c=25, T_a=20: T = 20 + 500 / 25 = 40
    result = pvsyst_cell(500, 20, u_c=25, module_efficiency=0.0, alpha_absorption=1.0)
    assert result == pytest.approx(40.0, rel=1e-12)


def test_zero_irradiance_returns_air_temperature():
    assert pvsyst_cell(0, 12.5) == pytest.approx(12.5, rel=1e-12)


def test_zero_absorption_returns_air_temperature():
    assert pvsyst_cell(1000, 12.5, alpha_absorption=0.0) == pytest.approx(12.5, rel=1e-12)


def test_air_temperature_enters_additively():
    base = pvsyst_cell(700, 10)
    shifted = pvsyst_cell(700, 15)
    assert shifted - base == pytest.approx(5.0, rel=1e-12)


def test_temperature_rise_is_linear_in_irradiance():
    ta = 15.0
    rise_1 = pvsyst_cell(400, ta) - ta
    rise_2 = pvsyst_cell(800, ta) - ta
    assert rise_2 == pytest.approx(2 * rise_1, rel=1e-12)


def test_temperature_rise_is_proportional_to_absorption():
    ta = 15.0
    rise_a = pvsyst_cell(1000, ta, alpha_absorption=0.5) - ta
    rise_b = pvsyst_cell(1000, ta, alpha_absorption=0.9) - ta
    assert rise_b == pytest.approx(rise_a * 0.9 / 0.5, rel=1e-12)


def test_wind_term_is_uc_plus_uv_times_ws():
    # alpha=1, eta=0, E=600, U_c=10, U_v=0.5, WS=4, T_a=0:
    # T = 600 / (10 + 0.5 * 4) = 600 / 12 = 50
    result = pvsyst_cell(
        600, 0, wind_speed=4, u_c=10, u_v=0.5,
        module_efficiency=0.0, alpha_absorption=1.0,
    )
    assert result == pytest.approx(50.0, rel=1e-12)


def test_higher_wind_lowers_temperature_when_uv_positive():
    calm = pvsyst_cell(1000, 20, wind_speed=1.0, u_v=2.0)
    windy = pvsyst_cell(1000, 20, wind_speed=5.0, u_v=2.0)
    assert windy < calm


def test_wind_has_no_effect_when_uv_zero():
    calm = pvsyst_cell(1000, 20, wind_speed=0.5, u_v=0.0)
    windy = pvsyst_cell(1000, 20, wind_speed=10.0, u_v=0.0)
    assert windy == pytest.approx(calm, rel=1e-12)


def test_lower_loss_factor_gives_higher_temperature():
    # Insulated mounting (U_c=15) runs hotter than freestanding (U_c=29).
    freestanding = pvsyst_cell(1000, 10, u_c=29.0)
    insulated = pvsyst_cell(1000, 10, u_c=15.0)
    assert insulated > freestanding


def test_insulated_mounting_value():
    # T = 10 + 0.9 * 1000 * 0.9 / 15 = 10 + 54 = 64
    result = pvsyst_cell(1000, 10, u_c=15.0, u_v=0.0)
    assert result == pytest.approx(64.0, rel=1e-12)


def test_cell_temperature_not_below_air_temperature():
    for poa in (0, 100, 500, 1000, 1200):
        assert pvsyst_cell(poa, 5.0) >= 5.0


def test_array_inputs_match_scalar_calls():
    poa = np.array([0.0, 250.0, 600.0, 1000.0])
    ta = np.array([-5.0, 0.0, 15.0, 30.0])
    ws = np.array([0.5, 1.0, 3.0, 8.0])

    result = pvsyst_cell(poa, ta, wind_speed=ws, u_c=29.0, u_v=1.0)

    expected = np.array([
        pvsyst_cell(p, t, wind_speed=w, u_c=29.0, u_v=1.0)
        for p, t, w in zip(poa, ta, ws)
    ])
    assert result.shape == poa.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_inputs_match_reference_formula():
    poa = np.linspace(0, 1200, 7)
    ta = np.linspace(-10, 40, 7)
    result = pvsyst_cell(poa, ta, wind_speed=2.0, u_c=20.0, u_v=3.0,
                         module_efficiency=0.18, alpha_absorption=0.85)
    expected = _reference(poa, ta, 2.0, 20.0, 3.0, 0.18, 0.85)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
