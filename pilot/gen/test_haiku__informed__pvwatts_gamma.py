# generated: haiku / informed / pvwatts-gamma
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc

# Expected values follow the documented equation:
#   P = G/1000 * pdc0 * (1 + gamma * (T_cell - T_ref))
# The implementation currently computes (temp_cell + temp_ref), not
# (temp_cell - temp_ref). Tests whose inputs have temp_cell != -temp_ref
# are therefore expected to fail against the current code.


def test_stc_returns_pdc0():
    # 1000/1000 * 300 * (1 + (-0.004)*(25-25)) = 300 * 1 = 300
    result = pvwatts_dc(1000., 25., 300., -0.004)
    assert result == pytest.approx(300.)


def test_default_temp_ref_is_25():
    # 1.0 * 200 * (1 + (-0.004)*(45-25)) = 200 * (1 - 0.08) = 200 * 0.92 = 184
    result = pvwatts_dc(1000., 45., 200., -0.004)
    assert result == pytest.approx(184.)


def test_irradiance_scales_linearly():
    # 500/1000 * 400 * (1 + (-0.004)*0) = 0.5 * 400 = 200
    result = pvwatts_dc(500., 25., 400., -0.004)
    assert result == pytest.approx(200.)


def test_custom_temp_ref():
    # 1.0 * 100 * (1 + (-0.005)*(35-30)) = 100 * (1 - 0.025) = 100 * 0.975 = 97.5
    result = pvwatts_dc(1000., 35., 100., -0.005, temp_ref=30.)
    assert result == pytest.approx(97.5)


def test_temperature_coefficient_magnitude():
    # 1.0 * 1000 * (1 + (-0.002)*(75-25)) = 1000 * (1 - 0.10) = 900
    result = pvwatts_dc(1000., 75., 1000., -0.002)
    assert result == pytest.approx(900.)


def test_zero_irradiance_gives_zero():
    # 0/1000 * 500 * (...) = 0
    result = pvwatts_dc(0., 25., 500., -0.004)
    assert result == pytest.approx(0.)


def test_no_k_at_200_matches_linear_model():
    # 200/1000 * 500 * (1 + 0) = 0.2 * 500 = 100
    result = pvwatts_dc(200., 25., 500., -0.004)
    assert result == pytest.approx(100.)


def test_k_adjustment_at_200_matches_doc_example():
    # base = 0.2 * 500 * 1 = 100
    # err_1 at G=200: k*(1 - (1 - 200/200)^4) = k*(1 - 0) = 0.01
    # adjustment = pdc0 * err = 500 * 0.01 = 5
    # result = 100 - 5 = 95
    result = pvwatts_dc(200., 25., 500., -0.004, k=0.01)
    assert result == pytest.approx(95.)


def test_k_zero_has_no_effect():
    # base = 0.6 * 500 = 300; err_2 = 0 * (...) = 0; result = 300
    result = pvwatts_dc(600., 25., 500., -0.004, k=0.)
    assert result == pytest.approx(300.)


def test_k_adjustment_below_200():
    # base = 0.1 * 500 = 50
    # err_1 = 0.01 * (1 - (1 - 100/200)^4) = 0.01 * (1 - 0.0625) = 0.009375
    # adjustment = 500 * 0.009375 = 4.6875
    # result = 50 - 4.6875 = 45.3125
    result = pvwatts_dc(100., 25., 500., -0.004, k=0.01)
    assert result == pytest.approx(45.3125)


def test_k_adjustment_between_200_and_1000():
    # base = 0.4 * 500 = 200
    # err_2 = 0.01 * (1000 - 400) / (1000 - 200) = 0.01 * 600 / 800 = 0.0075
    # adjustment = 500 * 0.0075 = 3.75
    # result = 200 - 3.75 = 196.25
    result = pvwatts_dc(400., 25., 500., -0.004, k=0.01)
    assert result == pytest.approx(196.25)


def test_k_adjustment_vanishes_at_1000():
    # base = 1.0 * 500 = 500; err_2 = 0.01 * (1000 - 1000) / 800 = 0
    # result = 500
    result = pvwatts_dc(1000., 25., 500., -0.004, k=0.01)
    assert result == pytest.approx(500.)


def test_k_adjustment_above_1000_without_cap():
    # base = 1.5 * 500 = 750
    # err_2 = 0.01 * (1000 - 1500) / 800 = -0.00625
    # adjustment = 500 * (-0.00625) = -3.125; result = 750 - (-3.125) = 753.125
    result = pvwatts_dc(1500., 25., 500., -0.004, k=0.01, cap_adjustment=False)
    assert result == pytest.approx(753.125)


def test_cap_removes_adjustment_above_1000():
    # base = 1.5 * 500 = 750; cap sets err = 0 for G >= 1000; result = 750
    result = pvwatts_dc(1500., 25., 500., -0.004, k=0.01, cap_adjustment=True)
    assert result == pytest.approx(750.)


def test_cap_does_not_change_below_1000():
    # base = 0.6 * 500 = 300
    # err_2 = 0.01 * (1000 - 600) / 800 = 0.005; adjustment = 500 * 0.005 = 2.5
    # result = 300 - 2.5 = 297.5
    result = pvwatts_dc(600., 25., 500., -0.004, k=0.01, cap_adjustment=True)
    assert result == pytest.approx(297.5)


def test_negative_power_clipped_to_zero():
    # base = 0.2 * 100 = 20; err_1 at G=200 = k = 1.0; adjustment = 100 * 1.0 = 100
    # raw = 20 - 100 = -80 -> clipped to 0
    result = pvwatts_dc(200., 25., 100., -0.004, k=1.0)
    assert result == pytest.approx(0.)


def test_scalar_with_k_returns_float():
    # result = 95.0 (see test_k_adjustment_at_200_matches_doc_example)
    result = pvwatts_dc(200., 25., 500., -0.004, k=0.01)
    assert isinstance(result, float)


def test_array_input_with_k():
    # G=200:  base 100,      err_1 = 0.01, adj 5,      result 95
    # G=1000: base 500,      err_2 = 0,    adj 0,      result 500
    # G=1500: base 750,      err_2 = -0.00625, adj -3.125, result 753.125
    g = np.array([200., 1000., 1500.])
    result = pvwatts_dc(g, 25., 500., -0.004, k=0.01, cap_adjustment=False)
    expected = np.array([95., 500., 753.125])
    np.testing.assert_allclose(result, expected, rtol=1e-12)
