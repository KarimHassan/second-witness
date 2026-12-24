# generated: haiku / code-visible / klucher-fprime
import numpy as np
import pytest

from pvlib.irradiance import klucher

# The published Klucher (1979) modulating function is F' = 1 - (DHI/GHI)^2.
# The implementation under test computes F = 1 - DHI/GHI (no square), which
# contradicts both the docstring and the literature. The reference below uses
# the published form, so tests that depend on F will fail until the code is fixed.


def _reference_klucher(tilt, az, dhi, ghi, zen, saz):
    """Independent evaluation of the published Klucher (1979) equation."""
    tilt_r = np.radians(np.asarray(tilt, dtype=float))
    zen_r = np.radians(np.asarray(zen, dtype=float))
    daz_r = np.radians(np.asarray(saz, dtype=float) - np.asarray(az, dtype=float))
    dhi = np.asarray(dhi, dtype=float)
    ghi = np.asarray(ghi, dtype=float)

    cos_inc = (np.cos(zen_r) * np.cos(tilt_r)
               + np.sin(zen_r) * np.sin(tilt_r) * np.cos(daz_r))
    cos_inc = np.maximum(cos_inc, 0.0)

    F = 1.0 - (dhi / ghi) ** 2

    term1 = 0.5 * (1.0 + np.cos(tilt_r))
    term2 = 1.0 + F * np.sin(tilt_r / 2.0) ** 3
    term3 = 1.0 + F * cos_inc ** 2 * np.sin(zen_r) ** 3
    return dhi * term1 * term2 * term3


CASES = [
    # tilt, surface_az, dhi, ghi, solar_zenith, solar_az
    (30.0, 180.0, 100.0, 600.0, 40.0, 150.0),
    (45.0, 90.0, 250.0, 800.0, 25.0, 100.0),
    (10.0, 270.0, 80.0, 120.0, 70.0, 250.0),
    (60.0, 0.0, 400.0, 450.0, 55.0, 20.0),
]


@pytest.mark.parametrize("tilt,az,dhi,ghi,zen,saz", CASES)
def test_matches_published_equation(tilt, az, dhi, ghi, zen, saz):
    expected = _reference_klucher(tilt, az, dhi, ghi, zen, saz)
    actual = klucher(tilt, az, dhi, ghi, zen, saz)
    assert float(actual) == pytest.approx(float(expected), rel=1e-9)


@pytest.mark.parametrize("tilt", [0.0, 15.0, 30.0, 60.0, 90.0])
def test_isotropic_sky_when_dhi_equals_ghi(tilt):
    # F = 0 when DHI == GHI under either form of F, so the result reduces to
    # DHI * (1 + cos(tilt)) / 2 regardless of sun position.
    dhi = 300.0
    actual = klucher(tilt, 180.0, dhi, dhi, 35.0, 120.0)
    expected = dhi * 0.5 * (1.0 + np.cos(np.radians(tilt)))
    assert float(actual) == pytest.approx(expected, rel=1e-9)


def test_horizontal_surface_matches_closed_form():
    # tilt = 0: term1 = 1 and term2 = 1, so only the circumsolar term remains.
    dhi, ghi, zen = 120.0, 500.0, 30.0
    F = 1.0 - (dhi / ghi) ** 2
    zen_r = np.radians(zen)
    expected = dhi * (1.0 + F * np.cos(zen_r) ** 2 * np.sin(zen_r) ** 3)
    actual = klucher(0.0, 0.0, dhi, ghi, zen, 0.0)
    assert float(actual) == pytest.approx(expected, rel=1e-9)


def test_surface_facing_away_from_sun_has_no_circumsolar_term():
    # Vertical north-facing surface with the sun due south gives a negative
    # cos(incidence), which is clamped to zero, so term3 == 1.
    dhi, ghi = 100.0, 500.0
    F = 1.0 - (dhi / ghi) ** 2
    expected = dhi * 0.5 * (1.0 + F * np.sin(np.radians(45.0)) ** 3)
    actual = klucher(90.0, 0.0, dhi, ghi, 45.0, 180.0)
    assert float(actual) == pytest.approx(expected, rel=1e-9)


def test_surface_facing_down_gets_zero():
    # tilt = 180 gives term1 = 0.
    actual = klucher(180.0, 0.0, 200.0, 600.0, 30.0, 0.0)
    assert float(actual) == pytest.approx(0.0, abs=1e-12)


def test_zero_dhi_gives_zero():
    actual = klucher(30.0, 180.0, 0.0, 500.0, 40.0, 150.0)
    assert float(actual) == 0.0


def test_zero_irradiance_is_finite_and_zero():
    # DHI = GHI = 0 gives 0/0 in F; the result must be finite and zero.
    actual = klucher(30.0, 180.0, 0.0, 0.0, 40.0, 150.0)
    assert np.all(np.isfinite(actual))
    assert float(actual) == 0.0


def test_array_input_matches_scalar_calls():
    cols = [np.array([row[i] for row in CASES], dtype=float) for i in range(6)]
    actual = np.asarray(klucher(*cols), dtype=float)
    expected = np.array([float(klucher(*row)) for row in CASES])
    assert actual.shape == (len(CASES),)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_output_nonnegative_for_valid_inputs():
    rng = np.random.default_rng(1234)
    n = 500
    ghi = rng.uniform(1.0, 1200.0, n)
    dhi = ghi * rng.uniform(0.0, 1.0, n)
    tilt = rng.uniform(0.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    zen = rng.uniform(0.0, 89.0, n)
    saz = rng.uniform(0.0, 360.0, n)
    actual = np.asarray(klucher(tilt, az, dhi, ghi, zen, saz), dtype=float)
    assert np.all(np.isfinite(actual))
    assert np.all(actual >= 0.0)
