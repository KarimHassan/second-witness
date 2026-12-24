# generated: haiku / undocumented / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs, get_extra_radiation

DOY = 172
ZENITH = 60.0
COS_Z = np.cos(np.radians(ZENITH))
KT_VALUES = [0.05, 0.21, 0.23, 0.5, 0.79, 0.81, 0.95]


def _dni_extra():
    return float(np.asarray(get_extra_radiation(DOY)))


def _ghi_for_kt(kt, zenith=ZENITH):
    return kt * _dni_extra() * np.cos(np.radians(zenith))


def _erbs_diffuse_fraction(kt):
    if kt <= 0.22:
        return 1.0 - 0.09 * kt
    if kt <= 0.8:
        return (0.9511 - 0.1604 * kt + 4.388 * kt**2
                - 16.638 * kt**3 + 12.336 * kt**4)
    return 0.165


@pytest.mark.parametrize("kt", KT_VALUES)
def test_kt_matches_target(kt):
    ghi = _ghi_for_kt(kt)
    out = erbs(ghi, ZENITH, DOY)
    assert float(out['kt']) == pytest.approx(kt, rel=1e-9)


@pytest.mark.parametrize("kt", KT_VALUES)
def test_diffuse_fraction_matches_erbs_piecewise(kt):
    ghi = _ghi_for_kt(kt)
    out = erbs(ghi, ZENITH, DOY)
    expected_df = _erbs_diffuse_fraction(kt)
    assert float(out['dhi']) / ghi == pytest.approx(expected_df, rel=1e-9)


@pytest.mark.parametrize("kt", KT_VALUES)
def test_dni_matches_erbs_expected_value(kt):
    ghi = _ghi_for_kt(kt)
    out = erbs(ghi, ZENITH, DOY)
    df = _erbs_diffuse_fraction(kt)
    expected_dni = ghi * (1.0 - df) / COS_Z
    assert float(out['dni']) == pytest.approx(expected_dni, rel=1e-9)


@pytest.mark.parametrize("kt", KT_VALUES)
def test_closure_ghi_equals_dhi_plus_dni_cos_zenith(kt):
    ghi = _ghi_for_kt(kt)
    out = erbs(ghi, ZENITH, DOY)
    reconstructed = float(out['dhi']) + float(out['dni']) * COS_Z
    assert reconstructed == pytest.approx(ghi, rel=1e-9)


@pytest.mark.parametrize("kt", KT_VALUES)
def test_dhi_bounded_by_ghi_for_valid_inputs(kt):
    ghi = _ghi_for_kt(kt)
    out = erbs(ghi, ZENITH, DOY)
    dhi = float(out['dhi'])
    assert 0.0 <= dhi <= ghi + 1e-12


def test_array_input_matches_scalar_evaluation():
    kts = np.array(KT_VALUES)
    ghi = _ghi_for_kt(kts)
    out = erbs(ghi, ZENITH, DOY)
    assert np.shape(out['dni']) == kts.shape
    assert np.shape(out['dhi']) == kts.shape
    assert np.shape(out['kt']) == kts.shape
    for i in range(kts.size):
        scalar = erbs(float(ghi[i]), ZENITH, DOY)
        np.testing.assert_allclose(out['dni'][i], scalar['dni'], rtol=1e-12)
        np.testing.assert_allclose(out['dhi'][i], scalar['dhi'], rtol=1e-12)
        np.testing.assert_allclose(out['kt'][i], scalar['kt'], rtol=1e-12)


def test_return_keys_for_day_of_year_input():
    out = erbs(_ghi_for_kt(0.5), ZENITH, DOY)
    assert set(out.keys()) == {'dni', 'dhi', 'kt'}


def test_kt_clipped_to_one_and_diffuse_fraction_is_high_kt_value():
    ghi = 2.0 * _dni_extra() * COS_Z
    out = erbs(ghi, ZENITH, DOY)
    assert float(out['kt']) == pytest.approx(1.0, rel=1e-9)
    assert float(out['dhi']) / ghi == pytest.approx(0.165, rel=1e-9)


def test_zero_ghi_gives_zero_dhi_and_dni():
    out = erbs(0.0, ZENITH, DOY)
    assert float(out['dhi']) == pytest.approx(0.0, abs=1e-12)
    assert float(out['dni']) == pytest.approx(0.0, abs=1e-12)


def test_zenith_above_max_gives_zero_dni_and_dhi_equal_ghi():
    ghi = 100.0
    out = erbs(ghi, 88.0, DOY)
    assert float(out['dni']) == 0.0
    assert float(out['dhi']) == pytest.approx(ghi, rel=1e-12)


def test_negative_ghi_gives_zero_dni_and_dhi_equal_ghi():
    ghi = -5.0
    out = erbs(ghi, ZENITH, DOY)
    assert float(out['dni']) == 0.0
    assert float(out['dhi']) == pytest.approx(ghi, rel=1e-12)
