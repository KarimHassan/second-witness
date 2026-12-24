# generated: haiku / code-visible / erbs-poly
import numpy as np
import pytest

from pvlib.irradiance import erbs

SOLAR_CONSTANT = 1366.1


def _extra_radiation(doy):
    # Spencer (1971) extraterrestrial irradiance, independent of the library.
    b = 2.0 * np.pi * (np.asarray(doy, dtype=float) - 1.0) / 365.0
    e0 = (1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b)
          + 0.000719 * np.cos(2.0 * b) + 0.000077 * np.sin(2.0 * b))
    return SOLAR_CONSTANT * e0


def _ghi_for_kt(kt, zenith, doy):
    return kt * _extra_radiation(doy) * np.cos(np.radians(zenith))


def _df_reference(kt):
    # Erbs et al. (1982), Eq. 1, written independently of the implementation.
    kt = np.asarray(kt, dtype=float)
    low = 1.0 - 0.09 * kt
    mid = (0.9511 - 0.1604 * kt + 4.388 * kt**2
           - 16.638 * kt**3 + 12.636 * kt**4)
    high = np.full_like(kt, 0.165)
    return np.where(kt <= 0.22, low, np.where(kt <= 0.8, mid, high))


DOY = 172


def test_returns_dict_with_expected_keys():
    ghi = _ghi_for_kt(0.5, 30.0, DOY)
    out = erbs(ghi, 30.0, DOY)
    assert isinstance(out, dict)
    assert set(out.keys()) == {"dni", "dhi", "kt"}


@pytest.mark.parametrize("zenith", [0.0, 30.0, 60.0, 75.0])
def test_kt_matches_definition(zenith):
    ghi = _ghi_for_kt(0.5, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    expected = ghi / (_extra_radiation(DOY) * np.cos(np.radians(zenith)))
    assert float(out["kt"]) == pytest.approx(float(expected), rel=1e-4)


@pytest.mark.parametrize("kt_target", [0.1, 0.5, 0.9])
def test_kt_recovers_target_value(kt_target):
    zenith = 30.0
    ghi = _ghi_for_kt(kt_target, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    assert float(out["kt"]) == pytest.approx(kt_target, rel=1e-3)


@pytest.mark.parametrize("kt_target", [0.1, 0.5, 0.9])
def test_diffuse_fraction_branch(kt_target):
    zenith = 30.0
    ghi = _ghi_for_kt(kt_target, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    kt = float(out["kt"])
    expected_dhi = float(_df_reference(kt)) * ghi
    assert float(out["dhi"]) == pytest.approx(expected_dhi, rel=1e-9)


def test_low_kt_branch_formula():
    zenith = 30.0
    ghi = _ghi_for_kt(0.1, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    kt = float(out["kt"])
    assert float(out["dhi"]) == pytest.approx((1.0 - 0.09 * kt) * ghi, rel=1e-9)


def test_high_kt_branch_is_constant_df():
    zenith = 30.0
    ghi = _ghi_for_kt(0.9, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    assert float(out["dhi"]) == pytest.approx(0.165 * ghi, rel=1e-9)


def test_polynomial_branch_over_range():
    zenith = 40.0
    kt_targets = np.linspace(0.25, 0.79, 25)
    ghi = _ghi_for_kt(kt_targets, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    kt = np.asarray(out["kt"], dtype=float)
    np.testing.assert_allclose(out["dhi"], _df_reference(kt) * ghi, rtol=1e-9)


def test_dhi_equals_df_times_ghi():
    zenith = np.full(50, 35.0)
    kt_targets = np.linspace(0.05, 0.95, 50)
    ghi = _ghi_for_kt(kt_targets, 35.0, DOY)
    out = erbs(ghi, zenith, DOY)
    kt = np.asarray(out["kt"], dtype=float)
    np.testing.assert_allclose(out["dhi"], _df_reference(kt) * ghi, rtol=1e-9)


def test_dni_formula():
    zenith = 50.0
    ghi = _ghi_for_kt(0.6, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    expected = (ghi - float(out["dhi"])) / np.cos(np.radians(zenith))
    assert float(out["dni"]) == pytest.approx(expected, rel=1e-9)


def test_closure_relation():
    zenith = np.linspace(10.0, 80.0, 40)
    kt_targets = np.linspace(0.1, 0.95, 40)
    ghi = _ghi_for_kt(kt_targets, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    recon = np.asarray(out["dni"]) * np.cos(np.radians(zenith)) + np.asarray(out["dhi"])
    np.testing.assert_allclose(recon, ghi, rtol=1e-9, atol=1e-9)


def test_default_max_zenith_zeroes_dni():
    zenith = 88.0
    ghi = 400.0
    out = erbs(ghi, zenith, DOY)
    assert float(out["dni"]) == 0.0
    assert float(out["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_custom_max_zenith_zeroes_dni():
    zenith = 70.0
    ghi = _ghi_for_kt(0.5, zenith, DOY)
    out = erbs(ghi, zenith, DOY, max_zenith=60)
    assert float(out["dni"]) == 0.0
    assert float(out["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_dni_retained_below_max_zenith():
    zenith = 70.0
    ghi = _ghi_for_kt(0.5, zenith, DOY)
    out = erbs(ghi, zenith, DOY, max_zenith=80)
    assert float(out["dni"]) > 0.0


def test_negative_ghi_gives_zero_dni_and_dhi_equal_ghi():
    zenith = 30.0
    ghi = -5.0
    out = erbs(ghi, zenith, DOY)
    assert float(out["dni"]) == 0.0
    assert float(out["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_min_cos_zenith_clamp():
    # cos(89 deg) is below 0.065, so kt must use the clamped denominator.
    zenith = 89.0
    ghi = _ghi_for_kt(0.3, 0.0, DOY) * 0.065
    out = erbs(ghi, zenith, DOY, max_zenith=90)
    assert float(out["kt"]) == pytest.approx(0.3, rel=1e-3)
    assert float(out["dhi"]) == pytest.approx(float(_df_reference(0.3)) * ghi, rel=1e-9)


def test_max_clearness_index_cap():
    zenith = 30.0
    ghi = 1.5 * _extra_radiation(DOY) * np.cos(np.radians(zenith))
    out = erbs(ghi, zenith, DOY)
    assert float(out["kt"]) == pytest.approx(1.0, rel=1e-12)
    assert float(out["dhi"]) == pytest.approx(0.165 * ghi, rel=1e-9)


def test_array_matches_scalar_calls():
    zeniths = np.array([20.0, 45.0, 65.0, 85.0])
    kts = np.array([0.15, 0.4, 0.7, 0.9])
    ghi = _ghi_for_kt(kts, zeniths, DOY)
    out = erbs(ghi, zeniths, DOY)
    for i in range(len(kts)):
        single = erbs(float(ghi[i]), float(zeniths[i]), DOY)
        assert float(out["dni"][i]) == pytest.approx(float(single["dni"]), rel=1e-12)
        assert float(out["dhi"][i]) == pytest.approx(float(single["dhi"]), rel=1e-12)
        assert float(out["kt"][i]) == pytest.approx(float(single["kt"]), rel=1e-12)


def test_outputs_finite_and_nonnegative_for_valid_inputs():
    zenith = np.linspace(5.0, 85.0, 60)
    kt_targets = np.linspace(0.05, 0.95, 60)
    ghi = _ghi_for_kt(kt_targets, zenith, DOY)
    out = erbs(ghi, zenith, DOY)
    for key in ("dni", "dhi", "kt"):
        assert np.all(np.isfinite(np.asarray(out[key], dtype=float)))
    assert np.all(np.asarray(out["dni"]) >= 0.0)
    assert np.all(np.asarray(out["dhi"]) >= 0.0)
