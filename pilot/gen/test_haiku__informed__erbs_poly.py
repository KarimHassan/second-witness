# generated: haiku / informed / erbs-poly
import numpy as np
import pytest

from pvlib.irradiance import erbs

# Extraterrestrial irradiance at doy=1 under the default Spencer (1971) model,
# solar constant 1366.1 W/m^2, B = 2*pi*(doy-1)/365 = 0:
#   factor = 1.00011 + 0.034221*cos(0) + 0.00128*sin(0)
#          + 0.000719*cos(0) + 0.000077*sin(0)
#          = 1.00011 + 0.034221 + 0.000719 = 1.03505
#   I0 = 1366.1 * 1.03505 = 1413.981805 W/m^2
I0 = 1366.1 * (1.00011 + 0.034221 + 0.000719)
DOY = 1
ZEN = 60.0    # cos(60 deg) = 0.5
COS60 = 0.5

# Erbs et al. (1982) Eq. 1 diffuse fraction, evaluated by hand:
#   Kt <= 0.22 :  DF = 1 - 0.09*Kt
#   0.22 < Kt <= 0.8 : DF = 0.9511 - 0.1604*Kt + 4.388*Kt^2
#                          - 16.638*Kt^3 + 12.336*Kt^4
#   Kt > 0.8 : DF = 0.165
# Note: the fourth-order coefficient in Eq. 1 is 12.336. Tests below that
# depend on the middle branch will fail if the implementation uses 12.636.


def _ghi_for_kt(kt):
    # kt = ghi / (I0 * cos z)  =>  ghi = kt * I0 * cos z, with cos z = 0.5
    return kt * I0 * COS60


def test_returns_dni_dhi_kt_keys():
    out = erbs(_ghi_for_kt(0.5), ZEN, DOY)
    assert set(out.keys()) == {'dni', 'dhi', 'kt'}


def test_kt_is_ghi_over_extraterrestrial_horizontal():
    # ghi = 0.5 * 1413.981805 * 0.5 = 353.49545125 ; kt = ghi / (I0 * 0.5) = 0.5
    ghi = _ghi_for_kt(0.5)
    out = erbs(ghi, ZEN, DOY)
    assert float(out['kt']) == pytest.approx(0.5, rel=1e-6)


def test_dhi_low_kt_branch():
    # Kt = 0.1 <= 0.22 : DF = 1 - 0.09*0.1 = 1 - 0.009 = 0.991
    ghi = _ghi_for_kt(0.1)
    expected_dhi = 0.991 * ghi
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dhi']) == pytest.approx(expected_dhi, rel=1e-6)


def test_dhi_middle_kt_branch_at_0_3():
    # Kt = 0.3 : DF = 0.9511 - 0.04812 + 0.39492 - 0.449226 + 0.0999216
    #          = 0.9485956
    ghi = _ghi_for_kt(0.3)
    expected_dhi = 0.9485956 * ghi
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dhi']) == pytest.approx(expected_dhi, rel=1e-4)


def test_dhi_middle_kt_branch_at_0_5():
    # Kt = 0.5 : DF = 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.771 = 0.65915
    ghi = _ghi_for_kt(0.5)
    expected_dhi = 0.65915 * ghi
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dhi']) == pytest.approx(expected_dhi, rel=1e-4)


def test_dhi_high_kt_branch():
    # Kt = 0.9 > 0.8 : DF = 0.165
    ghi = _ghi_for_kt(0.9)
    expected_dhi = 0.165 * ghi
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dhi']) == pytest.approx(expected_dhi, rel=1e-6)


def test_dni_closure_relation():
    # Kt = 0.5 : DF = 0.65915, so 1 - DF = 0.34085
    # DNI = (ghi - DHI)/cos(60) = 0.34085*ghi/0.5 = 0.6817*ghi
    ghi = _ghi_for_kt(0.5)
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dni']) == pytest.approx(0.6817 * ghi, rel=1e-4)
    # closure: DHI + DNI*cos(z) == GHI
    assert (float(out['dhi']) + float(out['dni']) * COS60
            == pytest.approx(ghi, rel=1e-4))


def test_continuity_of_diffuse_fraction_at_kt_0_8():
    # Middle branch at Kt = 0.8 :
    #   0.9511 - 0.12832 + 2.80832 - 8.518656 + 5.0528256 = 0.1652696
    # High branch gives 0.165. Gap is 2.7e-4.
    # If the coefficient were 12.636, the middle branch would give 0.2874 at
    # Kt = 0.8, a gap of about 0.12, which this test catches.
    for kt in (0.799, 0.801):
        ghi = _ghi_for_kt(kt)
        out = erbs(ghi, ZEN, DOY)
        df = float(out['dhi']) / ghi
        assert abs(df - 0.165) < 1e-3


def test_kt_clipped_to_one():
    # ghi = 1.5 * I0 * cos z gives raw Kt = 1.5, clipped to max_clearness_index = 1
    # Kt = 1 > 0.8 : DF = 0.165
    ghi = 1.5 * I0 * COS60
    out = erbs(ghi, ZEN, DOY)
    assert float(out['kt']) == pytest.approx(1.0, rel=1e-9)
    assert float(out['dhi']) == pytest.approx(0.165 * ghi, rel=1e-9)


def test_zenith_above_max_zenith_gives_zero_dni_and_dhi_equals_ghi():
    # zenith 88 > default max_zenith 87 : DNI = 0, DHI = GHI
    ghi = 400.0
    out = erbs(ghi, 88.0, DOY)
    assert float(out['dni']) == 0.0
    assert float(out['dhi']) == pytest.approx(ghi, rel=1e-12)


def test_custom_max_zenith_is_respected():
    # zenith 80 with max_zenith 75 : DNI = 0, DHI = GHI
    # zenith 80 with default max_zenith 87 : DNI > 0
    ghi = 400.0
    out_limited = erbs(ghi, 80.0, DOY, max_zenith=75)
    assert float(out_limited['dni']) == 0.0
    assert float(out_limited['dhi']) == pytest.approx(ghi, rel=1e-12)
    out_default = erbs(ghi, 80.0, DOY)
    assert float(out_default['dni']) > 0.0


def test_negative_ghi_gives_zero_dni_and_dhi_equals_ghi():
    ghi = -50.0
    out = erbs(ghi, ZEN, DOY)
    assert float(out['dni']) == 0.0
    assert float(out['dhi']) == pytest.approx(ghi, rel=1e-12)


def test_zero_ghi_gives_zero_irradiance():
    # GHI = 0 : Kt = 0, DF = 1 - 0 = 1, DHI = 0, DNI = (0 - 0)/0.5 = 0
    out = erbs(0.0, ZEN, DOY)
    assert float(out['dhi']) == pytest.approx(0.0, abs=1e-12)
    assert float(out['dni']) == pytest.approx(0.0, abs=1e-12)


def test_min_cos_zenith_floors_denominator_of_kt():
    # zenith 88 : cos(88 deg) = 0.0349 < 0.065, so the denominator uses 0.065
    # ghi = 0.3 * I0 * 0.065  =>  Kt = ghi / (I0 * 0.065) = 0.3
    ghi = 0.3 * I0 * 0.065
    out = erbs(ghi, 88.0, DOY)
    assert float(out['kt']) == pytest.approx(0.3, rel=1e-6)


def test_array_inputs_return_arrays_matching_scalar_behaviour():
    # Element 0: Kt = 0.1 : DF = 0.991
    # Element 1: Kt = 0.9 : DF = 0.165
    ghi = np.array([_ghi_for_kt(0.1), _ghi_for_kt(0.9)])
    zen = np.array([ZEN, ZEN])
    doy = np.array([DOY, DOY])
    out = erbs(ghi, zen, doy)
    expected_dhi = np.array([0.991 * ghi[0], 0.165 * ghi[1]])
    np.testing.assert_allclose(out['dhi'], expected_dhi, rtol=1e-6)
    assert np.shape(out['dni']) == (2,)
    assert np.shape(out['kt']) == (2,)
