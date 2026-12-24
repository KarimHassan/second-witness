# generated: haiku / informed / pw-kelvin
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _documented_pw(temp_c, rh_pct):
    # Direct evaluation of the documented equations in the docstring.
    # Kelvin conversion uses 273.15, the standard offset.
    T = np.asarray(temp_c, dtype=float) + 273.15
    theta = T / 273.15
    hv = 0.4976 + 1.5265 * theta + np.exp(13.6897 * theta - 14.9188 * theta**3)
    es = np.exp(22.330 - 49.140 * (100 / T) - 10.922 * (100 / T) ** 2
                - 0.39015 * T / 100)
    rho_v = 216.7 * (np.asarray(rh_pct, dtype=float) / 100.0) * es / T
    return 0.1 * hv * rho_v


def test_reference_value_0C_50pct():
    # T = 0 + 273.15 = 273.15 K, theta = T / 273.15 = 1
    # Hv = 0.4976 + 1.5265*1 + exp(13.6897 - 14.9188)
    #    = 0.4976 + 1.5265 + exp(-1.2291)
    #    = 0.4976 + 1.5265 + 0.292556 = 2.316656 km
    # 100/T = 0.366099; 100/T squared = 0.134029
    # ln(es) = 22.330 - 49.140*0.366099 - 10.922*0.134029 - 0.39015*2.7315
    #        = 22.330 - 17.990115 - 1.463851 - 1.065695 = 1.810339
    # es = exp(1.810339) = 6.11251 mb
    # rho_v = 216.7 * (50/100) * 6.11251 / 273.15 = 2.42135 g/m^3
    # Pw = 0.1 * 2.316656 * 2.42135 = 0.56094 cm
    # NOTE: the implementation uses a 273.0 offset instead of 273.15. The
    # documented Kelvin conversion is 273.15, so this test is expected to
    # expose that difference (about -0.85% at this point).
    result = gueymard94_pw(0.0, 50.0)
    assert result == pytest.approx(0.56094, rel=1e-3)


def test_pw_proportional_to_relative_humidity():
    # At T = 0 C the equation has no RH dependence except the linear
    # factor RH/100, and both values here are above the 0.1 cm floor:
    # Pw(100%) / Pw(50%) = (100/100) / (50/100) = 2
    pw_50 = gueymard94_pw(0.0, 50.0)
    pw_100 = gueymard94_pw(0.0, 100.0)
    assert pw_100 / pw_50 == pytest.approx(2.0, rel=1e-12)


def test_zero_humidity_matches_equation():
    # Equation: rho_v = 216.7 * (0/100) * es / T = 0, so Pw = 0.1 * Hv * 0 = 0.
    # NOTE: the implementation clamps the result to a minimum of 0.1 cm
    # (np.maximum), which is not part of the documented equation, so this
    # test is expected to fail on that clamp.
    assert gueymard94_pw(20.0, 0.0) == pytest.approx(0.0, abs=1e-12)


def test_array_input_matches_scalar_calls():
    temps = np.array([0.0, 10.0, 25.0])
    rhs = np.array([40.0, 60.0, 90.0])
    result = gueymard94_pw(temps, rhs)
    assert result.shape == (3,)
    for i in range(3):
        assert result[i] == pytest.approx(
            gueymard94_pw(float(temps[i]), float(rhs[i])), rel=1e-12)


def test_matches_documented_equation_over_grid():
    # Restricted to points where the equation exceeds the 0.1 cm clamp,
    # so the clamp does not affect the comparison.
    temps = np.array([0.0, 10.0, 20.0, 30.0])
    rhs = np.array([40.0, 60.0, 80.0, 100.0])
    for t in temps:
        for rh in rhs:
            expected = _documented_pw(t, rh)
            assert expected > 0.1
            assert gueymard94_pw(t, rh) == pytest.approx(float(expected), rel=1e-3)


def test_output_is_finite_and_nonnegative():
    temps = np.linspace(-20.0, 40.0, 13)
    rhs = np.linspace(0.0, 100.0, 11)
    T, RH = np.meshgrid(temps, rhs)
    result = gueymard94_pw(T, RH)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
