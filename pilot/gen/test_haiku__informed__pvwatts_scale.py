# generated: haiku / informed / pvwatts-scale
# NOTE: The implementation under test computes `effective_irradiance * 0.01 * pdc0`.
# The documented equation is P_dc = (G / 1000) * P_dc0 * (1 + gamma * (T_cell - T_ref)),
# so the implementation is 10x too large. The base-equation tests below are expected to fail
# against the current code, and every test that depends on the base term inherits that failure.
# All expected values below are computed from the documented equation and the Marion k
# definition; the arithmetic is shown beside each value.

import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def test_base_equation_stc():
    # P = (1000/1000) * 300 * (1 + (-0.004)*(25-25)) = 1 * 300 * 1 = 300
    result = pvwatts_dc(1000.0, 25.0, 300.0, -0.004)
    assert result == pytest.approx(300.0)


def test_base_equation_half_sun():
    # P = (500/1000) * 400 * (1 + 0) = 0.5 * 400 = 200
    result = pvwatts_dc(500.0, 25.0, 400.0, -0.004)
    assert result == pytest.approx(200.0)


def test_base_equation_temperature_derating():
    # P = (1000/1000) * 300 * (1 + (-0.004)*(45-25)) = 300 * (1 - 0.08) = 300 * 0.92 = 276
    result = pvwatts_dc(1000.0, 45.0, 300.0, -0.004)
    assert result == pytest.approx(276.0)


def test_base_equation_cold_cell_increases_power():
    # P = (1000/1000) * 250 * (1 + (-0.004)*(5-25)) = 250 * (1 + 0.08) = 250 * 1.08 = 270
    result = pvwatts_dc(1000.0, 5.0, 250.0, -0.004)
    assert result == pytest.approx(270.0)


def test_temp_ref_parameter_shifts_reference():
    # Tcell = Tref = 35 -> factor = 1
    # P = (800/1000) * 400 * 1 = 0.8 * 400 = 320
    result = pvwatts_dc(800.0, 35.0, 400.0, -0.004, temp_ref=35.0)
    assert result == pytest.approx(320.0)


def test_zero_irradiance_gives_zero_power():
    # P = (0/1000) * 300 * (...) = 0
    result = pvwatts_dc(0.0, 25.0, 300.0, -0.004)
    assert result == pytest.approx(0.0)


def test_k_docstring_example():
    # Docstring: 500 W module, 95 W at 200 W/m^2 -> k = (0.2*500 - 95)/500 = 0.01
    # Base at 200 W/m^2, 25 C: (200/1000) * 500 * 1 = 100
    # err_1 at G=200: k*(1 - (1 - 200/200)^4) = 0.01 * (1 - 0) = 0.01
    # pdc = 100 - 500 * 0.01 = 100 - 5 = 95
    result = pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01)
    assert result == pytest.approx(95.0)


def test_k_err1_region_below_200():
    # G=100, pdc0=500, gamma=0, Tcell=25, k=0.04
    # base = (100/1000) * 500 * 1 = 50
    # err_1 = 0.04 * (1 - (1 - 100/200)^4) = 0.04 * (1 - 0.0625) = 0.04 * 0.9375 = 0.0375
    # pdc = 50 - 500 * 0.0375 = 50 - 18.75 = 31.25
    result = pvwatts_dc(100.0, 25.0, 500.0, 0.0, k=0.04)
    assert result == pytest.approx(31.25)


def test_k_err2_region_above_200():
    # G=600, pdc0=500, gamma=0, Tcell=25, k=0.04
    # base = (600/1000) * 500 * 1 = 300
    # err_2 = 0.04 * (1000 - 600)/(1000 - 200) = 0.04 * 400/800 = 0.02
    # pdc = 300 - 500 * 0.02 = 300 - 10 = 290
    result = pvwatts_dc(600.0, 25.0, 500.0, 0.0, k=0.04)
    assert result == pytest.approx(290.0)


def test_k_continuous_at_200():
    # G=200, pdc0=500, gamma=0, Tcell=25, k=0.02
    # base = (200/1000) * 500 = 100
    # err_1 at 200 = 0.02 * (1 - 0) = 0.02; err_2 at 200 = 0.02 * 800/800 = 0.02 (continuous)
    # pdc = 100 - 500 * 0.02 = 100 - 10 = 90
    result = pvwatts_dc(200.0, 25.0, 500.0, 0.0, k=0.02)
    assert result == pytest.approx(90.0)


def test_k_zero_matches_no_adjustment():
    # With k=0 the adjustment is zero everywhere, so the result must equal the k=None result.
    # G=600, pdc0=500, gamma=-0.004, Tcell=45: base = 0.6 * 500 * (1 - 0.08) = 300 * 0.92 = 276
    no_k = pvwatts_dc(600.0, 45.0, 500.0, -0.004)
    zero_k = pvwatts_dc(600.0, 45.0, 500.0, -0.004, k=0.0)
    assert no_k == pytest.approx(276.0)
    assert zero_k == pytest.approx(276.0)


def test_k_array_matches_elementwise_values():
    # pdc0=500, gamma=0, Tcell=25, k=0.04
    # G=0:    base 0;   err_1 = 0                      -> pdc = 0
    # G=100:  base 50;  err_1 = 0.0375 -> 18.75         -> pdc = 31.25
    # G=200:  base 100; err = 0.04 -> 20                -> pdc = 80
    # G=600:  base 300; err_2 = 0.02 -> 10              -> pdc = 290
    # G=1000: base 500; err_2 = 0                       -> pdc = 500
    # G=1200: base 600; err_2 = 0.04*(-200)/800 = -0.01 -> -5 -> pdc = 605
    g = np.array([0.0, 100.0, 200.0, 600.0, 1000.0, 1200.0])
    expected = np.array([0.0, 31.25, 80.0, 290.0, 500.0, 605.0])
    result = pvwatts_dc(g, 25.0, 500.0, 0.0, k=0.04)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_negative_power_clipped_to_zero_at_200():
    # G=200, pdc0=500, gamma=0, Tcell=25, k=0.5
    # base = 100
    # err = 0.5 -> pdc0*err = 250
    # pdc = 100 - 250 = -150 -> clipped to 0
    result = pvwatts_dc(200.0, 25.0, 500.0, 0.0, k=0.5)
    assert result == pytest.approx(0.0)


def test_negative_power_clipped_to_zero_below_200():
    # G=100, pdc0=500, gamma=0, Tcell=25, k=0.2
    # base = 50
    # err_1 = 0.2 * 0.9375 = 0.1875 -> pdc0*err = 93.75
    # pdc = 50 - 93.75 = -43.75 -> clipped to 0
    result = pvwatts_dc(100.0, 25.0, 500.0, 0.0, k=0.2)
    assert result == pytest.approx(0.0)


def test_cap_adjustment_removes_boost_above_1000():
    # G=1200, pdc0=300, gamma=0, Tcell=25, k=0.1, cap_adjustment=True
    # base = (1200/1000) * 300 = 360
    # cap sets err = 0 for G >= 1000 -> pdc = 360
    result = pvwatts_dc(1200.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=True)
    assert result == pytest.approx(360.0)


def test_no_cap_applies_boost_above_1000():
    # G=1200, pdc0=300, gamma=0, Tcell=25, k=0.1, cap_adjustment=False
    # base = 360
    # err_2 = 0.1 * (1000 - 1200)/800 = 0.1 * (-200)/800 = -0.025
    # pdc = 360 - 300 * (-0.025) = 360 + 7.5 = 367.5
    result = pvwatts_dc(1200.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=False)
    assert result == pytest.approx(367.5)


def test_cap_has_no_effect_below_1000():
    # G=500, pdc0=300, gamma=0, Tcell=25, k=0.1
    # base = 150; err_2 = 0.1 * 500/800 = 0.0625; pdc = 150 - 300*0.0625 = 150 - 18.75 = 131.25
    capped = pvwatts_dc(500.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=True)
    uncapped = pvwatts_dc(500.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=False)
    assert capped == pytest.approx(131.25)
    assert uncapped == pytest.approx(131.25)


def test_cap_at_exactly_1000_matches_base():
    # G=1000: err_2 = 0 already, so cap and no-cap both give base = 1.0 * 300 = 300
    capped = pvwatts_dc(1000.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=True)
    uncapped = pvwatts_dc(1000.0, 25.0, 300.0, 0.0, k=0.1, cap_adjustment=False)
    assert capped == pytest.approx(300.0)
    assert uncapped == pytest.approx(300.0)


def test_scalar_input_with_k_returns_float():
    # Scalar input with k given must come back as a Python float (per the implementation's
    # type-preservation branch). P = 95 as in the docstring example.
    result = pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01)
    assert isinstance(result, float)
    assert result == pytest.approx(95.0)


def test_array_input_without_k_returns_array_values():
    # pdc0=300, gamma=-0.004, Tcell=45 -> factor 0.92
    # G=500:  0.5 * 300 * 0.92 = 138
    # G=1000: 1.0 * 300 * 0.92 = 276
    g = np.array([500.0, 1000.0])
    result = pvwatts_dc(g, 45.0, 300.0, -0.004)
    np.testing.assert_allclose(result, np.array([138.0, 276.0]), rtol=1e-12)
