# generated: astra / code-visible / passias-term4
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


def _reference_masking_angle(surface_tilt, gcr):
    """Numerically integrate the local masking angle over the row height."""
    nodes, weights = np.polynomial.legendre.leggauss(128)
    z = (nodes + 1) / 2
    beta = np.deg2rad(surface_tilt)
    vertical = gcr * (1 - z) * np.sin(beta)
    horizontal = 1 - gcr * (1 - z) * np.cos(beta)
    angles = np.arctan2(vertical, horizontal)
    return np.rad2deg(np.dot(weights, angles) / 2)


@pytest.mark.parametrize("surface_tilt", [1, 10, 25, 30, 45, 60, 75, 89, 90])
@pytest.mark.parametrize("gcr", [0.05, 0.2, 0.4, 0.5, 0.75, 0.95])
def test_masking_angle_matches_numerical_integration(surface_tilt, gcr):
    expected = _reference_masking_angle(surface_tilt, gcr)
    actual = masking_angle_passias(surface_tilt, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("gcr", [0.01, 0.25, 0.5, 0.9, 1.0])
def test_horizontal_panels_have_zero_masking_angle(gcr):
    actual = masking_angle_passias(0, gcr)
    np.testing.assert_allclose(actual, 0.0, atol=1e-12)


@pytest.mark.parametrize("surface_tilt", [0, 1, 15, 30, 45, 60, 90])
def test_zero_ground_coverage_has_zero_masking_angle(surface_tilt):
    actual = masking_angle_passias(surface_tilt, 0.0)
    np.testing.assert_allclose(actual, 0.0, atol=1e-12)


@pytest.mark.parametrize("gcr", [0.01, 0.1, 0.3, 0.5, 0.8, 1.0])
def test_vertical_panels_match_analytical_integral(gcr):
    # For vertical panels, the integrand reduces to arctan(gcr * (1 - z)).
    expected = np.rad2deg(
        np.arctan(gcr) - np.log1p(gcr**2) / (2 * gcr)
    )
    actual = masking_angle_passias(90, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("surface_tilt", [5, 15, 30, 45, 60, 80, 90])
def test_full_ground_coverage_matches_numerical_integration(surface_tilt):
    expected = _reference_masking_angle(surface_tilt, 1.0)
    actual = masking_angle_passias(surface_tilt, 1.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("gcr", [0.15, 0.5, 0.85])
def test_array_of_surface_tilts(gcr):
    tilts = np.array([0.0, 5.0, 20.0, 37.5, 45.0, 65.0, 90.0])
    expected = np.array([
        _reference_masking_angle(tilt, gcr) for tilt in tilts
    ])
    actual = masking_angle_passias(tilts, gcr)
    assert actual.shape == tilts.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_nan_tilts_are_preserved_without_affecting_valid_values():
    tilts = np.array([np.nan, 0.0, 30.0, np.nan, 60.0, 90.0])
    gcr = 0.4
    expected = np.array([
        np.nan,
        0.0,
        _reference_masking_angle(30.0, gcr),
        np.nan,
        _reference_masking_angle(60.0, gcr),
        _reference_masking_angle(90.0, gcr),
    ])
    actual = masking_angle_passias(tilts, gcr)
    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize("surface_tilt", [5, 20, 45, 60, 85, 90])
def test_masking_angle_increases_with_ground_coverage(surface_tilt):
    gcrs = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0]
    angles = np.array([
        masking_angle_passias(surface_tilt, gcr) for gcr in gcrs
    ])
    assert np.all(np.diff(angles) > 0)


@pytest.mark.parametrize("gcr", [0.05, 0.25, 0.5, 0.8, 1.0])
def test_average_is_between_upper_and_lower_edge_angles(gcr):
    tilts = np.array([1.0, 10.0, 30.0, 45.0, 60.0, 80.0, 90.0])
    beta = np.deg2rad(tilts)
    lower_edge = np.rad2deg(
        np.arctan2(gcr * np.sin(beta), 1 - gcr * np.cos(beta))
    )
    actual = masking_angle_passias(tilts, gcr)
    assert np.all(actual > 0)
    assert np.all(actual < lower_edge)
