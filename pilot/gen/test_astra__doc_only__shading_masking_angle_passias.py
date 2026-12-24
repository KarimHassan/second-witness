# generated: astra / doc-only / shading.masking_angle_passias
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


@pytest.mark.parametrize("gcr", [0.1, 0.25, 0.5, 0.8, 0.99])
def test_horizontal_surface(gcr):
    # beta = 0: sin(beta) = 0, so integral_0^1 atan(0) dz = 0 degrees.
    expected = 0.0
    assert masking_angle_passias(0.0, gcr) == pytest.approx(expected, abs=1e-12)


def test_vertical_surface_unit_gcr():
    # beta = 90, X = 1: integral_0^1 atan(u) du = pi/4 - log(2)/2 radians.
    expected = np.degrees(np.pi / 4 - np.log(2) / 2)
    assert masking_angle_passias(90.0, 1.0) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("gcr", [0.1, 0.25, 0.5, 0.75])
def test_vertical_surface(gcr):
    # beta = 90: integral_0^1 atan(gcr*u) du
    # = atan(gcr) - log(1 + gcr**2)/(2*gcr) radians.
    expected = np.degrees(np.arctan(gcr) - np.log1p(gcr**2) / (2 * gcr))
    assert masking_angle_passias(90.0, gcr) == pytest.approx(expected, abs=1e-10)


def test_sixty_degrees_half_gcr():
    # beta = 60, X = 2: X*cos(beta) = 1, so both arctangent terms vanish.
    # -sqrt(3)/2 * log(|2 - 5|) + sqrt(3)*log(2)
    # = sqrt(3)*log(2/sqrt(3)) radians.
    expected = np.degrees(np.sqrt(3) * np.log(2 / np.sqrt(3)))
    assert masking_angle_passias(60.0, 0.5) == pytest.approx(expected, abs=1e-10)


def test_forty_five_degrees_matching_gcr():
    # beta = 45, X = sqrt(2): X*cos(beta) = X*sin(beta) = 1.
    # -log(|2 - 3|)/2 + 0 + 0 + log(sqrt(2)) = log(2)/2 radians.
    expected = np.degrees(np.log(2) / 2)
    assert masking_angle_passias(45.0, 1 / np.sqrt(2)) == pytest.approx(
        expected, abs=1e-10
    )


def test_sixty_degrees_unit_gcr():
    # beta = 60, X = 1: both logarithms vanish.
    # (-1/2)*atan(-1/sqrt(3)) + (1/2)*atan(1/sqrt(3))
    # = pi/6 radians = 30 degrees.
    expected = 30.0
    assert masking_angle_passias(60.0, 1.0) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("surface_tilt", [1.0, 10.0, 25.0, 37.5, 55.0, 75.0, 89.9])
@pytest.mark.parametrize("gcr", [0.05, 0.2, 0.4, 0.65, 0.9, 1.0])
def test_against_integrated_masking_angle(surface_tilt, gcr):
    beta = np.radians(surface_tilt)
    nodes, weights = np.polynomial.legendre.leggauss(128)
    # u = 1 - z', mapped from [-1, 1] to [0, 1] by u = (nodes + 1)/2.
    u = (nodes + 1) / 2
    # Eq. 8: psi = atan(u*sin(beta)/(1/gcr - u*cos(beta))) radians.
    psi = np.arctan(u * np.sin(beta) / (1 / gcr - u * np.cos(beta)))
    # Average = (180/pi) * integral_0^1 psi du
    # = (180/pi) * sum(weights*psi)/2 by Gauss-Legendre quadrature.
    expected = np.degrees(np.dot(weights, psi) / 2)
    assert masking_angle_passias(surface_tilt, gcr) == pytest.approx(
        expected, rel=1e-10, abs=1e-10
    )


def test_array_of_surface_tilts():
    surface_tilt = np.array([0.0, 60.0, 90.0])
    gcr = 0.5
    expected = np.array([
        0.0,  # sin(0) = 0, so the integrand is zero everywhere.
        np.degrees(np.sqrt(3) * np.log(2 / np.sqrt(3))),  # X = 2: sqrt(3)*(log(2) - log(3)/2).
        np.degrees(np.arctan(0.5) - np.log(1.25)),  # atan(0.5) - log(1 + 0.5**2)/(2*0.5).
    ])
    actual = masking_angle_passias(surface_tilt, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
