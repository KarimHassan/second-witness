# generated: haiku / code-visible / pvwatts-gamma
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


# ---------------------------------------------------------------------------
# Irradiance-only behaviour (gamma_pdc = 0 isolates the irradiance term).
# ---------------------------------------------------------------------------

def test_power_linear_in_irradiance_without_temperature_effect():
    # P = G / 1000 * pdc0 when there is no temperature coefficient
    assert pvwatts_dc(500., 25., 300., 0.) == pytest.approx(150.)


def test_stc_returns_pdc0():
    assert pvwatts_dc(1000., 25., 300., 0.) == pytest.approx(300.)


def test_zero_irradiance_gives_zero_power():
    assert pvwatts_dc(0., 25., 300., 0.) == pytest.approx(0.)


def test_default_k_none_applies_no_adjustment():
    out = pvwatts_dc(600., 25., 500., 0.)
    assert out == pytest.approx(300.)


# ---------------------------------------------------------------------------
# Temperature behaviour. The documented model is
#   P = G/1000 * pdc0 * (1 + gamma * (T_cell - T_ref))
# so at T_cell == T_ref there must be no temperature derating.
# These tests FAIL against the current implementation, which uses
# (temp_cell + temp_ref) instead of (temp_cell - temp_ref).
# ---------------------------------------------------------------------------

def test_no_derating_at_reference_temperature():
    # At T_cell = T_ref = 25 C the temperature term must be exactly 1.
    out = pvwatts_dc(1000., 25., 300., -0.004, temp_ref=25.)
    assert out == pytest.approx(300.)


def test_no_derating_at_custom_reference_temperature():
    out = pvwatts_dc(1000., 35., 300., -0.004, temp_ref=35.)
    assert out == pytest.approx(300.)


def test_power_temperature_coefficient_formula():
    # T_cell = 45 C, T_ref = 25 C, gamma = -0.004 /C
    # P = 300 * (1 + -0.004 * 20) = 276
    out = pvwatts_dc(1000., 45., 300., -0.004)
    assert out == pytest.approx(276.)


def test_hot_cell_reduces_power():
    cold = pvwatts_dc(1000., 10., 300., -0.004)
    hot = pvwatts_dc(1000., 60., 300., -0.004)
    assert hot < cold < 300.


# ---------------------------------------------------------------------------
# Marion irradiance correction (k). gamma_pdc = 0, T_cell = T_ref = 25.
# ---------------------------------------------------------------------------

def test_k_docstring_example_at_200():
    # Module rated 500 W, produces 95 W at 200 W/m^2 -> k = 0.01
    out = pvwatts_dc(200., 25., 500., 0., k=0.01)
    assert out == pytest.approx(95.)


def test_k_no_adjustment_at_1000():
    out = pvwatts_dc(1000., 25., 500., 0., k=0.01)
    assert out == pytest.approx(500.)


def test_k_mid_range_adjustment():
    # base = 300; err = 0.01 * (1000 - 600) / 800 = 0.005; adj = 500 * 0.005
    out = pvwatts_dc(600., 25., 500., 0., k=0.01)
    assert out == pytest.approx(297.5)


def test_k_low_range_adjustment():
    # base = 50; err = 0.01 * (1 - (1 - 0.5)^4) = 0.009375; adj = 500 * 0.009375
    out = pvwatts_dc(100., 25., 500., 0., k=0.01)
    assert out == pytest.approx(45.3125)


def test_k_adjustment_continuous_at_200():
    below = pvwatts_dc(200. - 1e-9, 25., 500., 0., k=0.01)
    at = pvwatts_dc(200., 25., 500., 0., k=0.01)
    above = pvwatts_dc(200. + 1e-9, 25., 500., 0., k=0.01)
    assert below == pytest.approx(at, abs=1e-6)
    assert above == pytest.approx(at, abs=1e-6)


def test_k_zero_has_no_effect():
    without = pvwatts_dc(600., 25., 500., 0.)
    with_zero = pvwatts_dc(600., 25., 500., 0., k=0.)
    assert with_zero == pytest.approx(without)


def test_k_above_1000_increases_power_without_cap():
    # base = 600; err = 0.01 * (1000 - 1200) / 800 = -0.0025
    # adj = 600 + 500 * 0.0025 = 601.25
    out = pvwatts_dc(1200., 25., 500., 0., k=0.01, cap_adjustment=False)
    assert out == pytest.approx(601.25)


def test_cap_adjustment_removes_adjustment_above_1000():
    out = pvwatts_dc(1200., 25., 500., 0., k=0.01, cap_adjustment=True)
    assert out == pytest.approx(600.)


def test_cap_adjustment_has_no_effect_below_1000():
    without = pvwatts_dc(600., 25., 500., 0., k=0.01, cap_adjustment=False)
    with_cap = pvwatts_dc(600., 25., 500., 0., k=0.01, cap_adjustment=True)
    assert with_cap == pytest.approx(without)


def test_negative_power_clipped_to_zero():
    # base = 5 W; adjustment = 500 * 0.1 * 0.18549375 = 9.27 W -> negative
    out = pvwatts_dc(10., 25., 500., 0., k=0.1)
    assert out == pytest.approx(0.)


def test_scalar_input_with_k_returns_float():
    out = pvwatts_dc(600., 25., 500., 0., k=0.01)
    assert isinstance(out, float)


# ---------------------------------------------------------------------------
# Array inputs.
# ---------------------------------------------------------------------------

def test_array_input_with_k_matches_known_values():
    g = np.array([0., 100., 200., 600., 1000., 1200.])
    out = pvwatts_dc(g, 25., 500., 0., k=0.01, cap_adjustment=False)
    expected = np.array([0., 45.3125, 95., 297.5, 500., 601.25])
    np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-9)


def test_array_input_without_k_matches_scalar_calls():
    g = np.array([0., 250., 500., 1000.])
    out = pvwatts_dc(g, 25., 300., 0.)
    expected = np.array([pvwatts_dc(x, 25., 300., 0.) for x in g])
    np.testing.assert_allclose(out, expected)


def test_array_output_shape_preserved():
    g = np.linspace(0., 1200., 13)
    out = pvwatts_dc(g, 25., 500., -0.004, k=0.01)
    assert np.shape(out) == g.shape
