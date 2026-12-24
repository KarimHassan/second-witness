# generated: haiku / code-visible / enthalpy-digits
import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirEnthalpy

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference: ASHRAE Handbook - Fundamentals (2017) ch. 1 eqn 30, SI form.
#   h [J/kg] = (1.006*T + W*(2501 + 1.86*T)) * 1000
# The 2501 kJ/kg term is the latent heat of vaporization at 0 °C.
# The current implementation uses 2051 in this term, so the tests that depend on
# the humidity term are expected to fail until that constant is corrected.


def _expected_si(t_c, w):
    return (1.006 * t_c + w * (2501.0 + 1.86 * t_c)) * 1000.0


@pytest.mark.parametrize("t_c", [-40.0, -10.0, 0.0, 10.0, 20.0, 35.0, 50.0])
def test_dry_air_enthalpy_matches_sensible_term(t_c):
    # With zero humidity ratio, enthalpy is only the sensible term 1.006*T in kJ/kg.
    h = GetMoistAirEnthalpy(t_c, 0.0)
    assert np.isclose(h, 1.006 * t_c * 1000.0, rtol=0, atol=1e-6)


def test_zero_temperature_zero_humidity_gives_zero_enthalpy():
    assert np.isclose(GetMoistAirEnthalpy(0.0, 0.0), 0.0, atol=1e-9)


def test_reference_point_20C_humidity_0p01():
    # 20 °C, W = 0.01 kg/kg -> (1.006*20 + 0.01*(2501 + 1.86*20)) * 1000 = 45502 J/kg
    assert np.isclose(GetMoistAirEnthalpy(20.0, 0.01), 45502.0, rtol=0, atol=0.5)


@pytest.mark.parametrize(
    "t_c, w",
    [
        (-10.0, 0.001),
        (0.0, 0.005),
        (10.0, 0.008),
        (20.0, 0.01),
        (25.0, 0.012),
        (35.0, 0.02),
        (40.0, 0.025),
    ],
)
def test_matches_reference_formula(t_c, w):
    h = GetMoistAirEnthalpy(t_c, w)
    assert np.isclose(h, _expected_si(t_c, w), rtol=1e-9, atol=1e-6)


def test_humidity_contribution_at_20C():
    # Increment from W=0 to W=0.01 at 20 °C should equal 0.01*(2501 + 1.86*20)*1000 J/kg.
    delta = GetMoistAirEnthalpy(20.0, 0.01) - GetMoistAirEnthalpy(20.0, 0.0)
    assert np.isclose(delta, 0.01 * (2501.0 + 1.86 * 20.0) * 1000.0, atol=1e-6)


def test_enthalpy_increases_with_temperature_at_fixed_humidity():
    temps = np.linspace(-20.0, 45.0, 14)
    values = np.array([GetMoistAirEnthalpy(float(t), 0.008) for t in temps])
    assert np.all(np.diff(values) > 0)


def test_enthalpy_increases_with_humidity_ratio_at_fixed_temperature():
    ws = np.linspace(0.0, 0.03, 16)
    values = np.array([GetMoistAirEnthalpy(25.0, float(w)) for w in ws])
    assert np.all(np.diff(values) > 0)


def test_humidity_term_is_linear_in_humidity_ratio():
    t = 22.0
    h0 = GetMoistAirEnthalpy(t, 0.0)
    h1 = GetMoistAirEnthalpy(t, 0.004)
    h2 = GetMoistAirEnthalpy(t, 0.008)
    assert np.isclose(h2 - h0, 2.0 * (h1 - h0), rtol=1e-12, atol=1e-6)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(20.0, -0.001)


def test_tiny_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(20.0, -1e-12)


def test_humidity_ratio_below_minimum_is_bounded():
    # Values below MIN_HUM_RATIO are clamped, so a near-zero ratio should match zero ratio.
    h_zero = GetMoistAirEnthalpy(20.0, 0.0)
    h_tiny = GetMoistAirEnthalpy(20.0, 1e-15)
    assert np.isclose(h_tiny, h_zero, rtol=0, atol=1e-3)


def test_returns_float_for_numpy_float_inputs():
    h = GetMoistAirEnthalpy(np.float64(20.0), np.float64(0.01))
    assert isinstance(float(h), float)
    assert np.isclose(h, 45502.0, atol=0.5)
