# generated: haiku / undocumented / erbs-poly
import numpy as np
import pytest

from pvlib.irradiance import erbs

# Day of year used throughout. Extraterrestrial irradiance is recomputed here
# with the Spencer (1971) series, which is pvlib's default model, so the
# expected clearness index does not depend on erbs internals.
DOY = 172
SOLAR_CONSTANT = 1366.1


def _extra_radiation(doy):
    gamma = 2.0 * np.pi * (doy - 1) / 365.0
    e0 = (1.000110 + 0.034221 * np.cos(gamma) + 0.001280 * np.sin(gamma)
          + 0.000719 * np.cos(2 * gamma) + 0.000077 * np.sin(2 * gamma))
    return SOLAR_CONSTANT * e0


def _cosd(x):
    return np.cos(np.radians(x))


def _ghi_for_kt(kt, zenith, doy=DOY):
    return kt * _extra_radiation(doy) * _cosd(zenith)


def _erbs_diffuse_fraction(kt):
    kt = np.asarray(kt, dtype=float)
    low = 1.0 - 0.09 * kt
    mid = (0.9511 - 0.1604 * kt + 4.388 * kt ** 2
           - 16.638 * kt ** 3 + 12.636 * kt ** 4)
    return np.where(kt <= 0.22, low, np.where(kt <= 0.8, mid, 0.165))


KT_TARGETS = [0.05, 0.15, 0.30, 0.50, 0.70, 0.90]


@pytest.mark.parametrize("kt_target", KT_TARGETS)
def test_clearness_index_matches_definition(kt_target):
    zen = 30.0
    ghi = _ghi_for_kt(kt_target, zen)
    out = erbs(ghi, zen, DOY)
    # Tolerance allows for small differences in the extraterrestrial model.
    assert float(out["kt"]) == pytest.approx(kt_target, rel=1e-3)


@pytest.mark.parametrize("kt_target", KT_TARGETS)
@pytest.mark.parametrize("zen", [20.0, 45.0, 60.0])
def test_dhi_matches_erbs_polynomial(kt_target, zen):
    ghi = _ghi_for_kt(kt_target, zen)
    out = erbs(ghi, zen, DOY)
    kt = float(out["kt"])
    expected_dhi = _erbs_diffuse_fraction(kt) * ghi
    assert float(out["dhi"]) == pytest.approx(float(expected_dhi), rel=1e-9)


@pytest.mark.parametrize("kt_target", KT_TARGETS)
@pytest.mark.parametrize("zen", [20.0, 45.0, 60.0])
def test_closure_relationship_holds(kt_target, zen):
    ghi = _ghi_for_kt(kt_target, zen)
    out = erbs(ghi, zen, DOY)
    recon = float(out["dni"]) * _cosd(zen) + float(out["dhi"])
    assert recon == pytest.approx(ghi, rel=1e-9)


def test_low_kt_branch_uses_linear_formula():
    zen = 30.0
    ghi = _ghi_for_kt(0.10, zen)
    out = erbs(ghi, zen, DOY)
    kt = float(out["kt"])
    assert kt <= 0.22
    assert float(out["dhi"]) == pytest.approx((1 - 0.09 * kt) * ghi, rel=1e-9)


def test_high_kt_branch_uses_constant_diffuse_fraction():
    zen = 30.0
    ghi = _ghi_for_kt(0.90, zen)
    out = erbs(ghi, zen, DOY)
    assert float(out["kt"]) > 0.8
    assert float(out["dhi"]) == pytest.approx(0.165 * ghi, rel=1e-9)


def test_clearness_index_clipped_to_one():
    zen = 30.0
    ghi = 2.0 * _ghi_for_kt(1.0, zen)  # kt would be 2 without the clip
    out = erbs(ghi, zen, DOY)
    assert float(out["kt"]) == pytest.approx(1.0, rel=1e-12)
    assert float(out["dhi"]) == pytest.approx(0.165 * ghi, rel=1e-9)


def test_diffuse_fraction_between_zero_and_one_on_grid():
    kt_grid = np.linspace(0.0, 1.0, 501)
    df = _erbs_diffuse_fraction(kt_grid)
    assert np.all(df >= 0.0)
    assert np.all(df <= 1.0)


def test_zero_ghi_gives_zero_dni_and_dhi():
    zen = 30.0
    out = erbs(0.0, zen, DOY)
    assert float(out["kt"]) == pytest.approx(0.0, abs=1e-12)
    assert float(out["dni"]) == pytest.approx(0.0, abs=1e-12)
    assert float(out["dhi"]) == pytest.approx(0.0, abs=1e-12)


def test_zenith_above_max_zenith_sets_dni_zero_and_dhi_equals_ghi():
    ghi = 100.0
    out = erbs(ghi, 88.0, DOY)
    assert float(out["dni"]) == 0.0
    assert float(out["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_custom_max_zenith_is_respected():
    ghi = 100.0
    zen = 80.0
    out_default = erbs(ghi, zen, DOY)
    out_strict = erbs(ghi, zen, DOY, max_zenith=75)
    assert float(out_default["dni"]) > 0.0
    assert float(out_strict["dni"]) == 0.0
    assert float(out_strict["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_negative_ghi_sets_dni_zero_and_dhi_equals_ghi():
    zen = 30.0
    ghi = -50.0
    out = erbs(ghi, zen, DOY)
    assert float(out["dni"]) == 0.0
    assert float(out["dhi"]) == pytest.approx(ghi, rel=1e-12)


def test_array_input_matches_scalar_calls():
    zen = 30.0
    kts = np.array(KT_TARGETS)
    ghi = _ghi_for_kt(kts, zen)
    out = erbs(ghi, np.full_like(ghi, zen), DOY)
    for i in range(len(kts)):
        scalar = erbs(float(ghi[i]), zen, DOY)
        assert out["dni"][i] == pytest.approx(float(scalar["dni"]), rel=1e-12)
        assert out["dhi"][i] == pytest.approx(float(scalar["dhi"]), rel=1e-12)
        assert out["kt"][i] == pytest.approx(float(scalar["kt"]), rel=1e-12)


def test_output_keys_present():
    out = erbs(_ghi_for_kt(0.5, 30.0), 30.0, DOY)
    assert set(out.keys()) >= {"dni", "dhi", "kt"}
