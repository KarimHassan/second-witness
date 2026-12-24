# generated: haiku / code-visible / pvwatts-scale
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def _reference(g, t, pdc0, gamma, tref, k=None, cap=False):
    g = np.asarray(g, dtype=float)
    t = np.asarray(t, dtype=float)
    base = g / 1000.0 * pdc0 * (1.0 + gamma * (t - tref))
    if k is None:
        return base
    err_low = k * (1.0 - (1.0 - g / 200.0) ** 4)
    err_high = k * (1000.0 - g) / 800.0
    err = np.where(g <= 200.0, err_low, err_high)
    if cap:
        err = np.where(g >= 1000.0, 0.0, err)
    return np.maximum(base - pdc0 * err, 0.0)


def test_stc_returns_pdc0():
    assert pvwatts_dc(1000.0, 25.0, 300.0, -0.004) == pytest.approx(300.0)


def test_power_scales_linearly_with_irradiance():
    assert pvwatts_dc(500.0, 25.0, 300.0, -0.004) == pytest.approx(150.0)
    assert pvwatts_dc(250.0, 25.0, 300.0, -0.004) == pytest.approx(75.0)


def test_zero_irradiance_gives_zero_power():
    assert pvwatts_dc(0.0, 25.0, 300.0, -0.004) == pytest.approx(0.0)


def test_temperature_coefficient_applied():
    # 0.5 * 300 * (1 + (-0.004) * (45 - 25)) = 150 * 0.92 = 138
    assert pvwatts_dc(500.0, 45.0, 300.0, -0.004) == pytest.approx(138.0)


def test_custom_reference_temperature():
    # 1000/1000 * 200 * (1 + (-0.005) * (30 - 20)) = 200 * 0.95 = 190
    result = pvwatts_dc(1000.0, 30.0, 200.0, -0.005, temp_ref=20.0)
    assert result == pytest.approx(190.0)


def test_power_decreases_with_temperature_for_negative_gamma():
    cold = pvwatts_dc(800.0, 10.0, 300.0, -0.004)
    hot = pvwatts_dc(800.0, 60.0, 300.0, -0.004)
    assert hot < cold


def test_array_inputs_match_elementwise_scalar_results():
    g = np.array([0.0, 200.0, 500.0, 800.0, 1000.0])
    t = np.array([10.0, 25.0, 35.0, 45.0, 60.0])
    result = pvwatts_dc(g, t, 300.0, -0.004)
    expected = np.array([
        pvwatts_dc(gi, ti, 300.0, -0.004) for gi, ti in zip(g, t)
    ])
    np.testing.assert_allclose(result, expected)


def test_k_none_matches_base_model():
    g = np.linspace(0.0, 1200.0, 25)
    result = pvwatts_dc(g, 40.0, 300.0, -0.004, k=None)
    expected = g / 1000.0 * 300.0 * (1.0 + -0.004 * (40.0 - 25.0))
    np.testing.assert_allclose(result, expected)


def test_k_zero_leaves_power_unchanged():
    g = np.linspace(0.0, 1200.0, 25)
    with_k = pvwatts_dc(g, 35.0, 300.0, -0.004, k=0.0)
    without_k = pvwatts_dc(g, 35.0, 300.0, -0.004)
    np.testing.assert_allclose(with_k, without_k)


def test_k_definition_at_200_wm2_docstring_example():
    # 500 W module producing 95 W at 200 W/m^2 gives k = 0.01
    result = pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01)
    assert result == pytest.approx(95.0)


def test_k_definition_at_200_wm2_general():
    # k = (0.2*pdc0 - P200) / pdc0, so P200 = 0.2*pdc0 - k*pdc0
    pdc0, k = 400.0, 0.03
    p200 = 0.2 * pdc0 - k * pdc0
    result = pvwatts_dc(200.0, 25.0, pdc0, -0.004, k=k)
    assert result == pytest.approx(p200)


def test_k_low_irradiance_branch_formula():
    # G=100: base = 30; err = k*(1-(1-0.5)^4) = 0.02*0.9375 = 0.01875
    # pdc = 30 - 300*0.01875 = 24.375
    result = pvwatts_dc(100.0, 25.0, 300.0, -0.004, k=0.02)
    assert result == pytest.approx(24.375)


def test_k_high_irradiance_branch_formula():
    # G=600: base = 180; err = 0.02*(1000-600)/800 = 0.01
    # pdc = 180 - 300*0.01 = 177
    result = pvwatts_dc(600.0, 25.0, 300.0, -0.004, k=0.02)
    assert result == pytest.approx(177.0)


def test_k_continuous_at_200_wm2():
    k = 0.02
    below = pvwatts_dc(200.0 - 1e-9, 25.0, 300.0, -0.004, k=k)
    above = pvwatts_dc(200.0 + 1e-9, 25.0, 300.0, -0.004, k=k)
    assert below == pytest.approx(above, abs=1e-6)


def test_k_has_no_effect_at_1000_wm2():
    result = pvwatts_dc(1000.0, 25.0, 300.0, -0.004, k=0.02)
    assert result == pytest.approx(300.0)


def test_k_increases_power_above_1000_without_cap():
    # G=1200: base = 360; err = 0.02*(1000-1200)/800 = -0.005
    # pdc = 360 + 300*0.005 = 361.5
    result = pvwatts_dc(1200.0, 25.0, 300.0, -0.004, k=0.02)
    assert result == pytest.approx(361.5)


def test_cap_adjustment_removes_adjustment_above_1000():
    result = pvwatts_dc(1200.0, 25.0, 300.0, -0.004, k=0.02,
                        cap_adjustment=True)
    assert result == pytest.approx(360.0)


def test_cap_adjustment_at_1000_wm2_unchanged():
    uncapped = pvwatts_dc(1000.0, 25.0, 300.0, -0.004, k=0.02)
    capped = pvwatts_dc(1000.0, 25.0, 300.0, -0.004, k=0.02,
                        cap_adjustment=True)
    assert capped == pytest.approx(uncapped)


def test_cap_adjustment_below_1000_unchanged():
    g = np.linspace(0.0, 999.0, 50)
    uncapped = pvwatts_dc(g, 30.0, 300.0, -0.004, k=0.02)
    capped = pvwatts_dc(g, 30.0, 300.0, -0.004, k=0.02,
                        cap_adjustment=True)
    np.testing.assert_allclose(capped, uncapped)


def test_cap_adjustment_only_affects_above_1000():
    g = np.array([500.0, 900.0, 1000.0, 1100.0, 1300.0])
    t = np.full_like(g, 25.0)
    capped = pvwatts_dc(g, t, 300.0, -0.004, k=0.02, cap_adjustment=True)
    expected = _reference(g, t, 300.0, -0.004, 25.0, k=0.02, cap=True)
    np.testing.assert_allclose(capped, expected)
    np.testing.assert_allclose(capped[3:], g[3:] / 1000.0 * 300.0)


def test_negative_power_clipped_to_zero_with_k():
    # base = 30; err = 0.5*0.9375 = 0.46875; pdc = 30 - 140.625 < 0
    result = pvwatts_dc(100.0, 25.0, 300.0, -0.004, k=0.5)
    assert result == pytest.approx(0.0)


def test_negative_power_clipped_elementwise_with_k():
    g = np.array([100.0, 600.0, 1000.0])
    t = np.full_like(g, 25.0)
    result = pvwatts_dc(g, t, 300.0, -0.004, k=0.5)
    expected = _reference(g, t, 300.0, -0.004, 25.0, k=0.5)
    np.testing.assert_allclose(result, expected)
    assert np.all(result >= 0.0)


def test_scalar_with_k_returns_float():
    result = pvwatts_dc(600.0, 25.0, 300.0, -0.004, k=0.02)
    assert isinstance(result, float)


def test_array_with_k_matches_reference_on_grid():
    g = np.linspace(0.0, 1400.0, 57)
    t = np.linspace(-5.0, 70.0, 57)
    for k in (0.0, 0.01, 0.03):
        for cap in (False, True):
            result = pvwatts_dc(g, t, 350.0, -0.0045, k=k,
                                cap_adjustment=cap)
            expected = _reference(g, t, 350.0, -0.0045, 25.0, k=k, cap=cap)
            np.testing.assert_allclose(result, expected, atol=1e-9)
