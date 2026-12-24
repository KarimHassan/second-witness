# generated: haiku / undocumented / pvwatts-scale
# NOTE: The implementation scales irradiance by 0.01. The PVWatts model requires G/1000 (0.001).
# The expected values below use the PVWatts formula, so the tests that check absolute power fail
# against the current implementation (for example, at G=1000 and pdc0=100 it returns 1000, not 100).
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def _marion_err(G, k):
    G = np.asarray(G, dtype=float)
    err_1 = k * (1 - (1 - G / 200) ** 4)
    err_2 = k * (1000 - G) / (1000 - 200)
    return np.where(G <= 200, err_1, err_2)


def _expected(G, Tc, pdc0, gamma, Tref=25.0, k=None, cap=False):
    G = np.asarray(G, dtype=float)
    base = G / 1000.0 * pdc0 * (1 + gamma * (Tc - Tref))
    if k is None:
        return base
    err = _marion_err(G, k)
    if cap:
        err = np.where(G >= 1000, 0.0, err)
    pdc = base - pdc0 * err
    return np.where(pdc < 0, 0.0, pdc)


def test_rated_conditions_return_pdc0():
    result = pvwatts_dc(1000.0, 25.0, 250.0, -0.004)
    assert result == pytest.approx(250.0)


def test_power_scales_linearly_with_irradiance():
    full = pvwatts_dc(1000.0, 25.0, 250.0, -0.004)
    half = pvwatts_dc(500.0, 25.0, 250.0, -0.004)
    assert half == pytest.approx(full / 2)


def test_zero_irradiance_gives_zero_power():
    assert pvwatts_dc(0.0, 25.0, 250.0, -0.004) == pytest.approx(0.0)


def test_temperature_derating():
    # 20 K above reference with gamma = -0.004 /K gives an 8% loss
    result = pvwatts_dc(1000.0, 45.0, 250.0, -0.004)
    assert result == pytest.approx(250.0 * (1 - 0.08))


def test_custom_reference_temperature():
    result = pvwatts_dc(1000.0, 30.0, 250.0, -0.004, temp_ref=20.0)
    assert result == pytest.approx(250.0 * (1 - 0.04))


def test_array_input_matches_elementwise_scalar_calls():
    G = np.array([0.0, 200.0, 500.0, 800.0, 1000.0, 1100.0])
    Tc = np.array([10.0, 25.0, 35.0, 40.0, 50.0, 60.0])
    result = pvwatts_dc(G, Tc, 300.0, -0.0035)
    expected = np.array([
        pvwatts_dc(g, t, 300.0, -0.0035) for g, t in zip(G, Tc)
    ])
    np.testing.assert_allclose(result, expected)


def test_array_input_matches_formula():
    G = np.linspace(0, 1200, 25)
    Tc = np.full_like(G, 40.0)
    result = pvwatts_dc(G, Tc, 300.0, -0.0035)
    np.testing.assert_allclose(result, _expected(G, Tc, 300.0, -0.0035))


def test_k_zero_matches_no_correction():
    G = np.array([100.0, 300.0, 900.0])
    Tc = np.array([20.0, 30.0, 40.0])
    without = pvwatts_dc(G, Tc, 250.0, -0.004)
    with_zero = pvwatts_dc(G, Tc, 250.0, -0.004, k=0.0)
    np.testing.assert_allclose(with_zero, without)


def test_marion_error_at_200_w_m2_equals_k_times_pdc0():
    G, Tc, pdc0, gamma, k = 200.0, 25.0, 250.0, -0.004, 0.1
    base = G / 1000.0 * pdc0
    result = pvwatts_dc(G, Tc, pdc0, gamma, k=k)
    assert result == pytest.approx(base - pdc0 * k)


def test_marion_matches_formula_across_range():
    G = np.linspace(0, 1200, 61)
    Tc = np.full_like(G, 35.0)
    k = 0.05
    result = pvwatts_dc(G, Tc, 250.0, -0.004, k=k)
    np.testing.assert_allclose(result, _expected(G, Tc, 250.0, -0.004, k=k))


def test_marion_error_is_continuous_at_200():
    # Lower and upper branches of the error term must agree at G = 200
    k = 0.1
    eps = 1e-6
    below = pvwatts_dc(200.0 - eps, 25.0, 250.0, -0.004, k=k)
    above = pvwatts_dc(200.0 + eps, 25.0, 250.0, -0.004, k=k)
    assert below == pytest.approx(above, abs=1e-3)


def test_negative_power_is_clipped_to_zero():
    result = pvwatts_dc(100.0, 25.0, 250.0, -0.004, k=5.0)
    assert result == pytest.approx(0.0)


def test_negative_power_clipped_elementwise():
    G = np.array([100.0, 900.0])
    result = pvwatts_dc(G, 25.0, 250.0, -0.004, k=5.0)
    assert np.all(result >= 0)
    assert result[0] == pytest.approx(0.0)


def test_cap_adjustment_removes_error_above_1000():
    G, Tc, pdc0, gamma, k = 1200.0, 25.0, 250.0, -0.004, 0.1
    result = pvwatts_dc(G, Tc, pdc0, gamma, k=k, cap_adjustment=True)
    assert result == pytest.approx(G / 1000.0 * pdc0)


def test_cap_adjustment_does_not_change_values_below_1000():
    G = np.linspace(0, 990, 20)
    Tc = np.full_like(G, 30.0)
    without = pvwatts_dc(G, Tc, 250.0, -0.004, k=0.1, cap_adjustment=False)
    with_cap = pvwatts_dc(G, Tc, 250.0, -0.004, k=0.1, cap_adjustment=True)
    np.testing.assert_allclose(with_cap, without)


def test_cap_adjustment_matches_formula():
    G = np.linspace(0, 1500, 31)
    Tc = np.full_like(G, 30.0)
    result = pvwatts_dc(G, Tc, 250.0, -0.004, k=0.1, cap_adjustment=True)
    np.testing.assert_allclose(
        result, _expected(G, Tc, 250.0, -0.004, k=0.1, cap=True))


def test_scalar_input_with_k_returns_float():
    result = pvwatts_dc(500.0, 30.0, 250.0, -0.004, k=0.05)
    assert isinstance(result, float)


def test_output_is_non_negative_for_valid_inputs():
    G = np.linspace(0, 1200, 50)
    Tc = np.linspace(-10, 70, 50)
    result = pvwatts_dc(G, Tc, 250.0, -0.004, k=0.1)
    assert np.all(np.asarray(result) >= 0)
