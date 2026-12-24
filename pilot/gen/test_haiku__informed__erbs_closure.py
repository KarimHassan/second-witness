# generated: haiku / informed / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs


SOLAR_CONSTANT = 1366.1  # W m-2


def _extra_radiation(doy):
    # Spencer (1971) Fourier series for the eccentricity correction E0,
    # I0 = Gsc * E0 with B = 2*pi*(doy - 1)/365.
    # For doy=1: B=0, E0 = 1.00011 + 0.034221 + 0.000719 = 1.03505,
    # I0 = 1366.1 * 1.03505 = 1413.98 W m-2.
    B = 2 * np.pi * (doy - 1) / 365.0
    e0 = (1.00011 + 0.034221 * np.cos(B) + 0.00128 * np.sin(B)
          + 0.000719 * np.cos(2 * B) + 0.000077 * np.sin(2 * B))
    return SOLAR_CONSTANT * e0


def _cos_deg(z):
    return np.cos(np.radians(z))


def _erbs_df(kt):
    # Erbs, Klein & Duffie (1982), Eq. 1: piecewise diffuse fraction in Kt.
    kt = np.asarray(kt, dtype=float)
    low = 1.0 - 0.09 * kt
    mid = (0.9511 - 0.1604 * kt + 4.388 * kt**2
           - 16.638 * kt**3 + 12.336 * kt**4)
    return np.where(kt <= 0.22, low, np.where(kt <= 0.8, mid, 0.165))


def test_returns_dni_dhi_kt_keys():
    out = erbs(500.0, 30.0, 100)
    assert set(out.keys()) == {'dni', 'dhi', 'kt'}


def test_kt_equals_ghi_over_extraterrestrial_horizontal():
    # doy=1, Z=0: I0 = 1413.98 W m-2, cos Z = 1
    # kt = 700 / 1413.98 = 0.49509
    out = erbs(700.0, 0.0, 1)
    assert out['kt'] == pytest.approx(700.0 / (_extra_radiation(1) * 1.0), rel=2e-3)
    assert out['kt'] == pytest.approx(0.49509, rel=2e-3)


def test_dhi_is_diffuse_fraction_times_ghi_mid_kt():
    ghi = np.array([400.0, 600.0, 800.0])
    out = erbs(ghi, 0.0, 1)
    # kt = 400/1413.98 = 0.2829, 600/1413.98 = 0.4243, 800/1413.98 = 0.5658
    assert np.all((out['kt'] > 0.22) & (out['kt'] <= 0.8))
    np.testing.assert_allclose(out['dhi'], _erbs_df(out['kt']) * ghi, rtol=1e-12)


def test_diffuse_fraction_mid_range_anchor():
    # kt = 0.5 by construction: GHI = 0.5 * I0 = 706.99 W m-2 (Z=0)
    # DF(0.5) = 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.771 = 0.65915
    # DHI = 0.65915 * 706.99 = 466.0
    ghi = 0.5 * _extra_radiation(1)
    out = erbs(ghi, 0.0, 1)
    assert out['kt'] == pytest.approx(0.5, rel=2e-3)
    assert out['dhi'] / ghi == pytest.approx(0.65915, rel=5e-3)


def test_low_clearness_branch_and_dni_uses_ghi_minus_dhi():
    # doy=1, Z=0, GHI=100: kt = 100/1413.98 = 0.070728 (< 0.22)
    # DF = 1 - 0.09*0.070728 = 0.993635 ; DHI = 99.3635
    # DNI = (GHI - DHI)/cos Z = (100 - 99.3635)/1 = 0.6365
    out = erbs(100.0, 0.0, 1)
    kt = out['kt']
    assert kt < 0.22
    expected_dhi = (1.0 - 0.09 * kt) * 100.0
    expected_dni = (100.0 - expected_dhi) / 1.0
    assert out['dhi'] == pytest.approx(expected_dhi, rel=1e-12)
    assert out['dni'] == pytest.approx(expected_dni, rel=1e-9)
    assert out['dni'] == pytest.approx(0.6365, rel=2e-3)


@pytest.mark.parametrize('zenith', [0.0, 30.0, 60.0, 75.0])
def test_closure_ghi_equals_dhi_plus_dni_cos_zenith(zenith):
    # Documented: DNI = (GHI - DHI)/cos Z, so DHI + DNI*cos Z = GHI exactly.
    ghi = np.array([150.0, 400.0, 700.0, 1000.0])
    out = erbs(ghi, zenith, 172)
    lhs = out['dni'] * _cos_deg(zenith) + out['dhi']
    np.testing.assert_allclose(lhs, ghi, rtol=1e-10)


def test_high_clearness_branch_fixed_diffuse_fraction():
    # doy=1, Z=0, GHI=1200: kt = 1200/1413.98 = 0.8487 > 0.8 -> DF = 0.165
    # DHI = 0.165 * 1200 = 198.0
    # DNI = (1200 - 198)/1 = 1002.0
    out = erbs(1200.0, 0.0, 1)
    assert out['kt'] > 0.8
    assert out['dhi'] == pytest.approx(198.0, rel=1e-12)
    assert out['dni'] == pytest.approx(1002.0, rel=1e-12)

    # doy=1, Z=60 (cos = 0.5), GHI=600: kt = 600/(1413.98*0.5) = 0.8487 > 0.8
    # DHI = 0.165 * 600 = 99.0
    # DNI = (600 - 99)/0.5 = 1002.0
    out = erbs(600.0, 60.0, 1)
    assert out['kt'] > 0.8
    assert out['dhi'] == pytest.approx(99.0, rel=1e-12)
    assert out['dni'] == pytest.approx(1002.0, rel=1e-12)


def test_kt_clipped_to_one_when_cos_zenith_floored():
    # Z=90: cos is ~0, floored at min_cos_zenith = 0.065
    # kt_raw = 100/(1413.98*0.065) = 1.088 -> clipped to max_clearness_index = 1
    out = erbs(100.0, 90.0, 1)
    assert out['kt'] == pytest.approx(1.0, rel=1e-12)


def test_min_cos_zenith_floor_used_in_kt():
    # Z=90, min_cos_zenith=0.5: kt = 100/(1413.98*0.5) = 0.14146
    out = erbs(100.0, 90.0, 1, min_cos_zenith=0.5)
    assert out['kt'] == pytest.approx(100.0 / (_extra_radiation(1) * 0.5), rel=2e-3)
    assert out['kt'] == pytest.approx(0.14146, rel=2e-3)


def test_dni_zero_above_default_max_zenith():
    # Documented: DNI set to 0 for zenith > max_zenith (default 87)
    out = erbs(100.0, 88.0, 1)
    assert out['dni'] == 0.0


def test_dni_zero_above_custom_max_zenith():
    out = erbs(100.0, 80.0, 1, max_zenith=75)
    assert out['dni'] == 0.0


def test_dni_positive_below_max_zenith():
    # Z=85, cos = 0.08716; GHI=50: kt = 50/(1413.98*0.08716) = 0.406 (mid branch)
    # DF ~ 0.831 -> DHI ~ 41.6 ; DNI = (50 - 41.6)/0.08716 ~ 96.7 > 0
    out = erbs(50.0, 85.0, 1)
    assert out['dni'] > 0


def test_kt_depends_on_day_of_year_through_eccentricity():
    # kt is proportional to 1/I0 and I0 is proportional to E0.
    # E0(doy=1) = 1.03505 ; E0(doy=186) = 0.96659 (computed from Spencer series)
    # kt(186)/kt(1) = 1.03505/0.96659 = 1.0708
    k1 = erbs(600.0, 0.0, 1)['kt']
    k186 = erbs(600.0, 0.0, 186)['kt']
    assert k186 > k1
    assert k186 / k1 == pytest.approx(1.03505 / 0.96659, rel=2e-3)


def test_vector_inputs_match_scalar_calls():
    ghi = np.array([100.0, 600.0, 1200.0])
    zen = np.array([0.0, 60.0, 0.0])
    out = erbs(ghi, zen, 1)
    assert np.shape(out['dni']) == (3,)
    for i in range(3):
        s = erbs(float(ghi[i]), float(zen[i]), 1)
        for key in ('dni', 'dhi', 'kt'):
            assert out[key][i] == pytest.approx(float(s[key]), rel=1e-12, abs=1e-12)


def test_physical_bounds_over_grid():
    ghi = np.linspace(10.0, 1200.0, 60)
    zen = np.linspace(0.0, 85.0, 60)
    out = erbs(ghi, zen, 172)
    assert np.all((out['kt'] >= 0) & (out['kt'] <= 1))
    assert np.all((out['dhi'] >= 0) & (out['dhi'] <= ghi + 1e-12))
    assert np.all(out['dni'] >= 0)
