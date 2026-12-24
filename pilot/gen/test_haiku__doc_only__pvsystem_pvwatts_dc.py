# generated: haiku / doc-only / pvsystem.pvwatts_dc
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def test_stc_returns_pdc0():
    # G=1000, Tcell=Tref=25 -> 1000/1000 * pdc0 * (1 + g*0) = pdc0 = 300
    assert pvwatts_dc(1000.0, 25.0, 300.0, -0.004) == pytest.approx(300.0)


def test_irradiance_scaling_linear():
    # G=500, Tcell=25 -> 500/1000 * 400 * 1 = 200
    assert pvwatts_dc(500.0, 25.0, 400.0, -0.004) == pytest.approx(200.0)


def test_zero_irradiance_gives_zero_power():
    # G=0 -> 0/1000 * pdc0 * (...) = 0, independent of temperature
    assert pvwatts_dc(0.0, 60.0, 300.0, -0.004) == pytest.approx(0.0)


def test_temperature_coefficient_applied():
    # G=1000, Tcell=45, Tref=25, gamma=-0.004, pdc0=300
    # factor = 1 + (-0.004)*(45-25) = 1 - 0.08 = 0.92
    # Pdc = 1000/1000 * 300 * 0.92 = 276
    assert pvwatts_dc(1000.0, 45.0, 300.0, -0.004) == pytest.approx(276.0)


def test_temperature_below_reference_increases_power():
    # G=1000, Tcell=5, Tref=25, gamma=-0.004, pdc0=300
    # factor = 1 + (-0.004)*(5-25) = 1 + 0.08 = 1.08
    # Pdc = 300 * 1.08 = 324
    assert pvwatts_dc(1000.0, 5.0, 300.0, -0.004) == pytest.approx(324.0)


def test_custom_temp_ref():
    # Tref=35, Tcell=35 -> factor = 1 + g*0 = 1
    # G=1000, pdc0=300 -> Pdc = 300
    assert pvwatts_dc(1000.0, 35.0, 300.0, -0.004, temp_ref=35.0) == pytest.approx(300.0)


def test_custom_temp_ref_changes_result():
    # Tref=35, Tcell=45, gamma=-0.004, G=1000, pdc0=300
    # factor = 1 + (-0.004)*(45-35) = 1 - 0.04 = 0.96
    # Pdc = 300 * 0.96 = 288
    assert pvwatts_dc(1000.0, 45.0, 300.0, -0.004, temp_ref=35.0) == pytest.approx(288.0)


def test_zero_gamma_ignores_temperature():
    # gamma=0 -> factor = 1 regardless of Tcell
    # G=800, pdc0=250 -> 0.8 * 250 = 200
    assert pvwatts_dc(800.0, 70.0, 250.0, 0.0) == pytest.approx(200.0)


def test_array_input_matches_elementwise():
    g = np.array([0.0, 500.0, 1000.0])
    t = np.array([25.0, 25.0, 45.0])
    # Expected: [0, 500/1000*400 = 200, 1000/1000*400*(1-0.004*20)=400*0.92=368]
    expected = np.array([0.0, 200.0, 368.0])
    result = pvwatts_dc(g, t, 400.0, -0.004)
    np.testing.assert_allclose(result, expected)


def test_k_none_equals_no_adjustment():
    base = pvwatts_dc(200.0, 25.0, 500.0, -0.004)
    result = pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=None)
    assert result == pytest.approx(base)
    # base: 200/1000 * 500 * 1 = 100


def test_k_adjustment_at_200_matches_definition():
    # Doc example: pdc0=500 W, k=0.01 -> P200 = 0.2*pdc0 - k*pdc0
    # Tcell=Tref=25 so the temperature factor is 1.
    # P200 = 0.2*500 - 0.01*500 = 100 - 5 = 95
    assert pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01) == pytest.approx(95.0)


def test_k_adjustment_at_200_general_definition():
    # k = (0.2*pdc0 - P200)/pdc0  =>  P200 = pdc0*(0.2 - k)
    # pdc0=400, k=0.03 -> P200 = 400*(0.2-0.03) = 400*0.17 = 68
    assert pvwatts_dc(200.0, 25.0, 400.0, -0.004, k=0.03) == pytest.approx(68.0)


def test_cap_adjustment_no_effect_at_and_above_1000():
    # With cap_adjustment=True, adjustment applies only below 1000 W/m^2.
    # At G=1000, Tcell=Tref: Pdc = pdc0 = 500 (no adjustment)
    assert pvwatts_dc(1000.0, 25.0, 500.0, -0.004, k=0.01,
                      cap_adjustment=True) == pytest.approx(500.0)
    # At G=1500, Tcell=Tref: unadjusted Pdc = 1.5 * 500 = 750
    assert pvwatts_dc(1500.0, 25.0, 500.0, -0.004, k=0.01,
                      cap_adjustment=True) == pytest.approx(750.0)


def test_cap_adjustment_still_applies_below_1000():
    # Below 1000 the cap does not remove the k adjustment.
    # G=200, pdc0=500, k=0.01 -> 95 (same as uncapped below 1000)
    assert pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01,
                      cap_adjustment=True) == pytest.approx(95.0)


def test_output_scales_with_pdc0():
    # Linear in pdc0: doubling pdc0 doubles power
    p1 = pvwatts_dc(600.0, 40.0, 300.0, -0.004)
    p2 = pvwatts_dc(600.0, 40.0, 600.0, -0.004)
    assert p2 == pytest.approx(2 * p1)
