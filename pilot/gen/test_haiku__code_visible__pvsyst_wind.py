# generated: haiku / code-visible / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


# Freestanding parameters, matching the values in the function's documentation table.
FREESTANDING = dict(u_c=29.0, u_v=0.0, module_efficiency=0.1, alpha_absorption=0.9)


def _expected(poa, ta, ws, u_c, u_v, eta, alpha):
    # Documented model: T_C = T_a + alpha * E * (1 - eta) / (U_c + U_v * WS)
    return ta + alpha * poa * (1 - eta) / (u_c + u_v * ws)


def test_docstring_example_freestanding():
    result = pvsyst_cell(1000, 10, **FREESTANDING)
    assert result == pytest.approx(37.93103448275862, rel=1e-12)


def test_default_arguments_match_freestanding_closed_form():
    result = pvsyst_cell(800, 20)
    expected = 20 + 0.9 * 800 * (1 - 0.1) / 29.0
    assert result == pytest.approx(expected, rel=1e-12)


def test_zero_irradiance_returns_air_temperature():
    assert pvsyst_cell(0.0, 15.0, **FREESTANDING) == pytest.approx(15.0)


def test_temperature_offset_is_one_to_one():
    base = pvsyst_cell(700, 5, **FREESTANDING)
    shifted = pvsyst_cell(700, 25, **FREESTANDING)
    assert shifted - base == pytest.approx(20.0, rel=1e-12)


def test_temperature_rise_is_linear_in_irradiance():
    ta = 12.0
    rise_500 = pvsyst_cell(500, ta, **FREESTANDING) - ta
    rise_1000 = pvsyst_cell(1000, ta, **FREESTANDING) - ta
    assert rise_1000 == pytest.approx(2 * rise_500, rel=1e-12)


def test_temperature_rise_scales_with_absorption():
    ta = 10.0
    full = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0, module_efficiency=0.1,
                       alpha_absorption=1.0)
    half = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0, module_efficiency=0.1,
                       alpha_absorption=0.5)
    assert (full - ta) == pytest.approx(2 * (half - ta), rel=1e-12)


def test_zero_efficiency_passes_all_absorbed_energy_to_heat():
    ta = 10.0
    result = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0, module_efficiency=0.0,
                         alpha_absorption=0.9)
    assert result == pytest.approx(ta + 0.9 * 1000 / 29.0, rel=1e-12)


def test_higher_efficiency_lowers_temperature():
    ta = 10.0
    low_eta = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0, module_efficiency=0.05)
    high_eta = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0, module_efficiency=0.20)
    assert high_eta < low_eta


def test_rise_is_inversely_proportional_to_u_c():
    ta = 10.0
    rise_29 = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0) - ta
    rise_58 = pvsyst_cell(1000, ta, u_c=58.0, u_v=0.0) - ta
    assert rise_58 == pytest.approx(rise_29 / 2, rel=1e-12)


def test_insulated_mounting_runs_hotter_than_freestanding():
    ta = 10.0
    freestanding = pvsyst_cell(1000, ta, u_c=29.0, u_v=0.0)
    insulated = pvsyst_cell(1000, ta, u_c=15.0, u_v=0.0)
    assert insulated > freestanding


def test_zero_u_v_makes_result_independent_of_wind_speed():
    ta = 10.0
    calm = pvsyst_cell(1000, ta, wind_speed=0.5, u_c=29.0, u_v=0.0)
    windy = pvsyst_cell(1000, ta, wind_speed=10.0, u_c=29.0, u_v=0.0)
    assert calm == pytest.approx(windy, rel=1e-12)


def test_wind_term_matches_documented_formula():
    # Documented model uses U_v * WS, so total loss = 20 + 5 * 2 = 30.
    # Expected temperature rise = 0.9 * 1000 * 0.9 / 30 = 27.
    result = pvsyst_cell(1000, 10, wind_speed=2.0, u_c=20.0, u_v=5.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(37.0, rel=1e-12)


def test_higher_wind_speed_cools_module_when_u_v_positive():
    ta = 10.0
    calm = pvsyst_cell(1000, ta, wind_speed=1.0, u_c=20.0, u_v=5.0)
    windy = pvsyst_cell(1000, ta, wind_speed=5.0, u_c=20.0, u_v=5.0)
    assert windy < calm


def test_wind_speed_zero_with_positive_u_v_uses_u_c_only():
    # With WS = 0 the wind term vanishes under the documented formula.
    ta = 10.0
    result = pvsyst_cell(1000, ta, wind_speed=0.0, u_c=20.0, u_v=5.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(ta + 0.9 * 1000 * 0.9 / 20.0, rel=1e-12)


@pytest.mark.parametrize(
    "poa, ta, ws, u_c, u_v, eta, alpha",
    [
        (1000, 25, 1.0, 29.0, 0.0, 0.1, 0.9),
        (600, -5, 3.0, 15.0, 1.2, 0.15, 0.85),
        (1200, 40, 0.5, 20.0, 6.0, 0.18, 0.95),
        (250, 0, 8.0, 29.0, 0.5, 0.12, 0.9),
    ],
)
def test_matches_documented_model_over_parameter_grid(poa, ta, ws, u_c, u_v, eta, alpha):
    result = pvsyst_cell(poa, ta, wind_speed=ws, u_c=u_c, u_v=u_v,
                         module_efficiency=eta, alpha_absorption=alpha)
    expected = _expected(poa, ta, ws, u_c, u_v, eta, alpha)
    assert result == pytest.approx(expected, rel=1e-12)


def test_array_inputs_are_computed_elementwise():
    poa = np.array([0.0, 500.0, 1000.0])
    ta = np.array([10.0, 15.0, 20.0])
    ws = np.array([1.0, 2.0, 4.0])
    result = pvsyst_cell(poa, ta, wind_speed=ws, u_c=20.0, u_v=3.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    expected = np.array([
        _expected(p, t, w, 20.0, 3.0, 0.1, 0.9) for p, t, w in zip(poa, ta, ws)
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_temperature_increases_monotonically_with_irradiance():
    irradiances = np.linspace(0, 1200, 25)
    temps = np.array([pvsyst_cell(e, 15.0, **FREESTANDING) for e in irradiances])
    assert np.all(np.diff(temps) > 0)
