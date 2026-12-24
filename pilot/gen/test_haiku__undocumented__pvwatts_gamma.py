# generated: haiku / undocumented / pvwatts-gamma
# NOTE: PVWatts defines the temperature term as (1 + gamma * (temp_cell - temp_ref)).
# The implementation under test uses (temp_cell + temp_ref). The temperature tests
# below encode the PVWatts formula, so they are expected to fail against the current code.
# The pandas Series index-preservation path is not covered because this file uses numpy only.

import numpy as np
import pytest
from pvlib.pvsystem import pvwatts_dc


# --- Basic DC power, no Marion correction -----------------------------------

def test_stc_output_equals_pdc0_with_temp_coefficient():
    # At STC (G=1000, Tcell=Tref=25) output must equal the nameplate pdc0.
    result = pvwatts_dc(1000.0, 25.0, 5000.0, -0.004)
    assert result == pytest.approx(5000.0)


def test_irradiance_scaling_without_temp_effect():
    # With gamma=0 the output is linear in irradiance: P = G/1000 * pdc0.
    result = pvwatts_dc(500.0, 25.0, 250.0, 0.0)
    assert result == pytest.approx(125.0)


def test_zero_irradiance_gives_zero_power():
    result = pvwatts_dc(0.0, 25.0, 1000.0, -0.004)
    assert result == pytest.approx(0.0)


def test_output_linear_in_pdc0():
    p1 = pvwatts_dc(800.0, 30.0, 1000.0, -0.003)
    p2 = pvwatts_dc(800.0, 30.0, 2000.0, -0.003)
    assert p2 == pytest.approx(2.0 * p1)


def test_cell_temperature_reduces_power_for_negative_gamma():
    cool = pvwatts_dc(1000.0, 25.0, 1000.0, -0.004)
    hot = pvwatts_dc(1000.0, 45.0, 1000.0, -0.004)
    assert hot < cool


def test_temperature_coefficient_expected_value():
    # PVWatts: factor = 1 + gamma*(Tcell - Tref) = 1 + (-0.004)*(45 - 25) = 0.92
    result = pvwatts_dc(1000.0, 45.0, 1000.0, -0.004)
    assert result == pytest.approx(920.0)


def test_explicit_temp_ref_is_used():
    # factor = 1 + (-0.004)*(35 - 20) = 0.94
    result = pvwatts_dc(1000.0, 35.0, 1000.0, -0.004, temp_ref=20.0)
    assert result == pytest.approx(940.0)


def test_default_temp_ref_is_25():
    # factor = 1 + (-0.004)*(35 - 25) = 0.96
    result = pvwatts_dc(1000.0, 35.0, 1000.0, -0.004)
    assert result == pytest.approx(960.0)


# --- Marion correction (k given) ---------------------------------------------

def test_k_zero_matches_no_correction():
    base = pvwatts_dc(800.0, 25.0, 1000.0, 0.0)
    corrected = pvwatts_dc(800.0, 25.0, 1000.0, 0.0, k=0.0)
    assert corrected == pytest.approx(base)


def test_marion_high_irradiance_branch():
    # G=800 (>200): base = 800; err = k*(1000-800)/800 = 0.1*0.25 = 0.025
    # adjustment = pdc0*err = 25; expected = 775
    result = pvwatts_dc(800.0, 25.0, 1000.0, 0.0, k=0.1)
    assert result == pytest.approx(775.0)


def test_marion_low_irradiance_branch():
    # G=100 (<=200): base = 100; err = k*(1-(1-0.5)^4) = 0.1*0.9375 = 0.09375
    # adjustment = 93.75; expected = 6.25
    result = pvwatts_dc(100.0, 25.0, 1000.0, 0.0, k=0.1)
    assert result == pytest.approx(6.25)


def test_marion_at_200_boundary():
    # At G=200 both branches give err = k; base = 200; expected = 200 - 1000*0.05 = 150
    result = pvwatts_dc(200.0, 25.0, 1000.0, 0.0, k=0.05)
    assert result == pytest.approx(150.0)


def test_marion_at_1000_has_no_error_term():
    # At G=1000 err_2 = 0, so output equals base 1000
    result = pvwatts_dc(1000.0, 25.0, 1000.0, 0.0, k=0.1)
    assert result == pytest.approx(1000.0)


def test_cap_adjustment_removes_error_above_1000():
    # G=1200, cap on: err forced to 0, so output = base = 1200
    result = pvwatts_dc(1200.0, 25.0, 1000.0, 0.0, k=0.1, cap_adjustment=True)
    assert result == pytest.approx(1200.0)


def test_no_cap_applies_error_above_1000():
    # G=1200, cap off: err = 0.1*(1000-1200)/800 = -0.025; adjustment = -25; expected = 1225
    result = pvwatts_dc(1200.0, 25.0, 1000.0, 0.0, k=0.1, cap_adjustment=False)
    assert result == pytest.approx(1225.0)


def test_cap_adjustment_does_not_change_values_below_1000():
    without_cap = pvwatts_dc(800.0, 25.0, 1000.0, 0.0, k=0.1, cap_adjustment=False)
    with_cap = pvwatts_dc(800.0, 25.0, 1000.0, 0.0, k=0.1, cap_adjustment=True)
    assert with_cap == pytest.approx(without_cap)
    assert with_cap == pytest.approx(775.0)


# --- Non-negativity -----------------------------------------------------------

def test_negative_power_is_clamped_to_zero_scalar():
    # G=100, k=1, pdc0=100: base=10, adjustment=93.75 -> -83.75 -> clamped to 0
    result = pvwatts_dc(100.0, 25.0, 100.0, 0.0, k=1.0)
    assert result == pytest.approx(0.0)


def test_scalar_with_k_returns_float():
    result = pvwatts_dc(800.0, 25.0, 1000.0, 0.0, k=0.1)
    assert isinstance(result, float)


# --- Array inputs -------------------------------------------------------------

def test_array_output_without_k_is_linear():
    g = np.array([0.0, 100.0, 800.0, 1000.0])
    result = pvwatts_dc(g, 25.0, 1000.0, 0.0)
    np.testing.assert_allclose(result, np.array([0.0, 100.0, 800.0, 1000.0]))


def test_array_output_with_k_matches_branches():
    g = np.array([100.0, 800.0])
    result = pvwatts_dc(g, 25.0, 1000.0, 0.0, k=0.1)
    np.testing.assert_allclose(result, np.array([6.25, 775.0]))


def test_array_negative_values_clamped_elementwise():
    # G=50: base 5, adj 68.36 -> clamp 0
    # G=100: base 10, adj 93.75 -> clamp 0
    # G=800: base 80, adj 25 -> 55
    g = np.array([50.0, 100.0, 800.0])
    result = pvwatts_dc(g, 25.0, 100.0, 0.0, k=1.0)
    np.testing.assert_allclose(result, np.array([0.0, 0.0, 55.0]), atol=1e-12)
