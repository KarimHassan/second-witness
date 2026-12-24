# generated: astra / undocumented / passias-term4
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


def _reference_masking_angle(surface_tilt, gcr):
    # Independently integrate the geometric masking angle over the row.
    nodes, weights = np.polynomial.legendre.leggauss(128)
    u = (nodes + 1) / 2
    beta = np.deg2rad(surface_tilt)
    angles = np.arctan2(
        gcr * u * np.sin(beta),
        1 - gcr * u * np.cos(beta),
    )
    return np.rad2deg(np.dot(weights, angles) / 2)


@pytest.mark.parametrize("surface_tilt", [1, 10, 30, 45, 60, 75, 89, 90])
@pytest.mark.parametrize("gcr", [0.01, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0])
def test_masking_angle_matches_geometric_integral(surface_tilt, gcr):
    expected = _reference_masking_angle(surface_tilt, gcr)
    actual = masking_angle_passias(surface_tilt, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("gcr", [0.01, 0.2, 0.5, 0.8, 1.0])
def test_vertical_surface(gcr):
    # For a vertical row the integrand reduces to arctan(gcr * u).
    expected = np.rad2deg(
        np.arctan(gcr) - np.log1p(gcr**2) / (2 * gcr)
    )
    actual = masking_angle_passias(90, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("gcr", [0.01, 0.25, 0.5, 0.99, 1.0])
def test_horizontal_surface(gcr):
    assert masking_angle_passias(0, gcr) == 0.0


@pytest.mark.parametrize("surface_tilt", [0, 1, 30, 45, 60, 90])
def test_zero_ground_coverage_ratio(surface_tilt):
    with np.errstate(invalid="ignore"):
        actual = masking_angle_passias(surface_tilt, 0)
    assert actual == 0.0


def test_array_of_surface_tilts():
    tilts = np.array([0.0, 5.0, 20.0, 37.5, 55.0, 80.0, 90.0])
    gcr = 0.4
    expected = np.array([
        _reference_masking_angle(tilt, gcr) for tilt in tilts
    ])
    actual = masking_angle_passias(tilts, gcr)
    assert actual.shape == tilts.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_array_of_ground_coverage_ratios():
    tilt = 35.0
    gcrs = np.array([0.0, 0.05, 0.2, 0.5, 0.85, 1.0])
    expected = np.array([
        _reference_masking_angle(tilt, gcr) for gcr in gcrs
    ])
    with np.errstate(invalid="ignore"):
        actual = masking_angle_passias(tilt, gcrs)
    assert actual.shape == gcrs.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_broadcast_surface_tilt_and_gcr():
    tilts = np.array([[0.0], [15.0], [45.0], [90.0]])
    gcrs = np.array([0.1, 0.35, 0.7, 1.0])
    expected = np.array([
        [_reference_masking_angle(tilt, gcr) for gcr in gcrs]
        for tilt in tilts[:, 0]
    ])
    actual = masking_angle_passias(tilts, gcrs)
    assert actual.shape == (4, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_nan_surface_tilt_preserved():
    tilts = np.array([0.0, np.nan, 30.0, np.nan, 90.0])
    gcr = 0.5
    expected = np.array([
        0.0,
        np.nan,
        _reference_masking_angle(30.0, gcr),
        np.nan,
        _reference_masking_angle(90.0, gcr),
    ])
    actual = masking_angle_passias(tilts, gcr)
    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True
    )


def test_nan_scalar_surface_tilt():
    assert np.isnan(masking_angle_passias(np.nan, 0.5))


def test_masking_angle_increases_with_gcr():
    gcrs = np.linspace(0.01, 1.0, 100)
    for tilt in [5, 30, 45, 60, 90]:
        angles = masking_angle_passias(tilt, gcrs)
        assert np.all(np.diff(angles) > 0)


def test_average_masking_angle_within_geometric_bounds():
    tilts = np.array([1, 15, 30, 45, 60, 75, 90])[:, None]
    gcrs = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 1.0])
    beta = np.deg2rad(tilts)
    maximum = np.rad2deg(
        np.arctan2(gcrs * np.sin(beta), 1 - gcrs * np.cos(beta))
    )
    actual = masking_angle_passias(tilts, gcrs)
    assert np.all(actual > 0)
    assert np.all(actual < maximum)
