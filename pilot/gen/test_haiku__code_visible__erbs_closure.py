# generated: haiku / code-visible / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs


SOLAR_CONSTANT = 1366.1


def _extra_irradiance(doy):
    # Spencer (1971) extraterrestrial normal irradiance, the default method.
    b = 2.0 * np.pi * (np.asarray(doy, dtype=float) - 1.0) / 365.0
    r = (1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b)
         + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b))
    return SOLAR_CONSTANT * r


def _cosd(z):
    return np.cos(np.radians(z))


def _erbs_df(kt):
    # Published Erbs piecewise diffuse fraction, written independently of the module.
    kt = np.asarray(kt, dtype=float)
    low = 1.0 - 0.09 * kt
    mid = (0.9511 - 0.1604 * kt + 4.388 * kt**2
           - 16.638 * kt**3 + 12.336 * kt**4)
    return np.select([kt <= 0.22, kt <= 0.8], [low, mid], default=0.165)


@pytest.mark.parametrize("doy", [1, 80, 172, 265, 365])
@pytest.mark.parametrize("zenith", [10.0, 35.0, 60.0])
def test_kt_matches_ghi_over_extraterrestrial_horizontal(doy, zenith):
    kt_target = 0.6
    ghi = kt_target * _extra_irradiance(doy) * _cosd(zenith)
    out = erbs(ghi, zenith, doy)
    np.testing.assert_allclose(out['kt'], kt_target, rtol=2e-3)


@pytest.mark.parametrize("kt_target", [0.05, 0.15, 0.3, 0.5, 0.7, 0.79, 0.9, 1.0])
def test_dhi_fraction_matches_erbs_piecewise_function(kt_target):
    zen = np.array([20.0, 40.0, 55.0])
    doy = 150
    ghi = kt_target * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    kt = np.asarray(out['kt'])
    np.testing.assert_allclose(out['dhi'] / ghi, _erbs_df(kt), rtol=1e-9)


def test_diffuse_fraction_literal_polynomial_at_mid_kt():
    zen = 30.0
    doy = 120
    ghi = 0.5 * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    # 0.9511 - 0.1604*0.5 + 4.388*0.25 - 16.638*0.125 + 12.336*0.0625 = 0.65915
    np.testing.assert_allclose(out['dhi'] / ghi, 0.65915, atol=5e-3)


def test_diffuse_fraction_high_kt_constant():
    zen = 30.0
    doy = 100
    ghi = 1.5 * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    np.testing.assert_allclose(out['kt'], 1.0, rtol=1e-12)
    np.testing.assert_allclose(out['dhi'] / ghi, 0.165, rtol=1e-12)


@pytest.mark.parametrize("kt_target", [0.2, 0.5, 0.75, 0.9])
def test_dni_formula_is_ghi_minus_dhi_over_cos_zenith(kt_target):
    # Docstring: DNI = (GHI - DHI) / cos(Z)
    zen = np.array([15.0, 45.0, 70.0])
    doy = 200
    ghi = kt_target * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    expected_dni = (ghi - out['dhi']) / _cosd(zen)
    np.testing.assert_allclose(out['dni'], expected_dni, rtol=1e-9)


@pytest.mark.parametrize("kt_target", [0.2, 0.5, 0.75, 0.9])
def test_closure_ghi_equals_dni_cos_zenith_plus_dhi(kt_target):
    zen = np.array([15.0, 45.0, 70.0])
    doy = 200
    ghi = kt_target * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    np.testing.assert_allclose(out['dni'] * _cosd(zen) + out['dhi'], ghi,
                               rtol=1e-9)


@pytest.mark.parametrize("kt_target", [0.05, 0.3, 0.6, 0.95])
def test_dhi_between_zero_and_ghi_for_valid_points(kt_target):
    zen = np.array([25.0, 50.0, 65.0])
    doy = 60
    ghi = kt_target * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    assert np.all(out['dhi'] >= 0)
    assert np.all(out['dhi'] <= ghi + 1e-12)


def test_dni_nonnegative_for_valid_points():
    zen = np.array([10.0, 40.0, 75.0])
    doy = 300
    ghi = 0.7 * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy)
    assert np.all(np.asarray(out['dni']) >= 0)


def test_dni_zero_and_dhi_equals_ghi_above_max_zenith():
    ghi = np.array([500.0])
    zen = np.array([88.0])
    out = erbs(ghi, zen, 172)
    np.testing.assert_array_equal(np.asarray(out['dni']), 0.0)
    np.testing.assert_allclose(out['dhi'], ghi)


def test_dni_zero_for_zenith_above_custom_max_zenith():
    doy = 172
    zen = 60.0
    ghi = 0.6 * _extra_irradiance(doy) * _cosd(zen)
    out = erbs(ghi, zen, doy, max_zenith=50)
    np.testing.assert_array_equal(np.asarray(out['dni']), 0.0)
    np.testing.assert_allclose(out['dhi'], ghi)


def test_dni_zero_and_dhi_equals_ghi_for_negative_ghi():
    ghi = np.array([-10.0])
    zen = np.array([30.0])
    out = erbs(ghi, zen, 172)
    np.testing.assert_array_equal(np.asarray(out['dni']), 0.0)
    np.testing.assert_allclose(out['dhi'], ghi)


def test_min_cos_zenith_limits_kt_denominator():
    doy = 172
    zen = 89.0
    min_cos = 0.065
    kt_target = 0.3
    ghi = kt_target * _extra_irradiance(doy) * min_cos
    out = erbs(ghi, zen, doy, max_zenith=95)
    np.testing.assert_allclose(out['kt'], kt_target, rtol=2e-3)


def test_scalar_inputs_return_scalar_outputs():
    out = erbs(500.0, 30.0, 172)
    assert isinstance(out, dict)
    for key in ('dni', 'dhi', 'kt'):
        assert key in out
        assert np.ndim(out[key]) == 0


def test_output_shape_matches_input_array():
    zen = np.linspace(10.0, 80.0, 7)
    ghi = np.full(7, 400.0)
    out = erbs(ghi, zen, 180)
    for key in ('dni', 'dhi', 'kt'):
        assert np.shape(out[key]) == (7,)
