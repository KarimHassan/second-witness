# generated: haiku / undocumented / pvsyst-sign
# Expected values follow the standard PVsyst cell-temperature relation:
#     T_cell = T_air + G * alpha * (1 - eta) / (u_c + u_v * wind_speed)
# The implementation under test uses (1 + module_efficiency) in place of
# (1 - module_efficiency). The tests below assert the standard relation, so
# any test that depends on nonzero efficiency is expected to fail until the
# implementation is corrected.

import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def _expected(poa, t_air, wind, u_c, u_v, eta, alpha):
    return t_air + poa * alpha * (1.0 - eta) / (u_c + u_v * wind)


def test_standard_reference_value():
    # G=1000, T_air=20, eta=0.1, alpha=0.9, u_c=29, u_v=0
    # 20 + 1000 * 0.9 * 0.9 / 29 = 47.931...
    result = pvsyst_cell(1000.0, 20.0, wind_speed=1.0, u_c=29.0, u_v=0.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(20.0 + 810.0 / 29.0, rel=1e-12)


def test_wind_term_applied_to_loss_factor():
    # total loss factor = 25 + 1.2 * 2 = 27.4
    poa, t_air, wind = 800.0, 15.0, 2.0
    eta, alpha = 0.15, 0.85
    result = pvsyst_cell(poa, t_air, wind_speed=wind, u_c=25.0, u_v=1.2,
                         module_efficiency=eta, alpha_absorption=alpha)
    assert result == pytest.approx(_expected(poa, t_air, wind, 25.0, 1.2, eta, alpha),
                                   rel=1e-12)


def test_zero_irradiance_returns_air_temperature():
    result = pvsyst_cell(0.0, 12.5, wind_speed=3.0, u_c=29.0, u_v=0.0)
    assert result == pytest.approx(12.5, abs=1e-12)


def test_zero_absorption_returns_air_temperature():
    result = pvsyst_cell(1000.0, 25.0, alpha_absorption=0.0)
    assert result == pytest.approx(25.0, abs=1e-12)


def test_zero_efficiency_equals_full_absorbed_heat():
    # With eta=0 both (1 - eta) and (1 + eta) reduce to 1.
    poa, t_air, alpha = 600.0, 10.0, 0.9
    result = pvsyst_cell(poa, t_air, u_c=20.0, u_v=0.0,
                         module_efficiency=0.0, alpha_absorption=alpha)
    assert result == pytest.approx(t_air + poa * alpha / 20.0, rel=1e-12)


def test_rise_is_linear_in_irradiance():
    t_air = 18.0
    kwargs = dict(wind_speed=1.5, u_c=29.0, u_v=0.0,
                  module_efficiency=0.12, alpha_absorption=0.9)
    rise_500 = pvsyst_cell(500.0, t_air, **kwargs) - t_air
    rise_1000 = pvsyst_cell(1000.0, t_air, **kwargs) - t_air
    assert rise_1000 == pytest.approx(2.0 * rise_500, rel=1e-12)


def test_rise_is_inversely_proportional_to_loss_factor():
    t_air, poa = 20.0, 900.0
    rise_a = pvsyst_cell(poa, t_air, wind_speed=1.0, u_c=20.0, u_v=0.0) - t_air
    rise_b = pvsyst_cell(poa, t_air, wind_speed=1.0, u_c=40.0, u_v=0.0) - t_air
    assert rise_a == pytest.approx(2.0 * rise_b, rel=1e-12)


def test_higher_wind_lowers_cell_temperature():
    t_air, poa = 20.0, 1000.0
    calm = pvsyst_cell(poa, t_air, wind_speed=0.0, u_c=25.0, u_v=1.2)
    windy = pvsyst_cell(poa, t_air, wind_speed=5.0, u_c=25.0, u_v=1.2)
    assert windy < calm


def test_higher_efficiency_reduces_temperature_rise():
    # Physically, more electrical output leaves less energy as heat.
    t_air, poa = 20.0, 1000.0
    low_eta = pvsyst_cell(poa, t_air, module_efficiency=0.05)
    high_eta = pvsyst_cell(poa, t_air, module_efficiency=0.20)
    assert high_eta < low_eta


def test_numpy_array_inputs_broadcast_elementwise():
    poa = np.array([0.0, 400.0, 1000.0])
    t_air = np.array([10.0, 15.0, 25.0])
    wind = np.array([1.0, 2.0, 3.0])
    eta, alpha = 0.1, 0.9
    result = pvsyst_cell(poa, t_air, wind_speed=wind, u_c=29.0, u_v=0.0,
                         module_efficiency=eta, alpha_absorption=alpha)
    expected = _expected(poa, t_air, wind, 29.0, 0.0, eta, alpha)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_cell_is_never_cooler_than_air_under_irradiance():
    poa = np.linspace(0.0, 1200.0, 25)
    t_air = 15.0
    result = pvsyst_cell(poa, t_air)
    assert np.all(result >= t_air - 1e-12)
