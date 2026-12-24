# generated: astra / informed / passias-term4
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


@pytest.mark.parametrize(
    "surface_tilt, gcr, expected",
    [
        (0.0, 0.5, 0.0),  # sin(0) = 0, so integral of atan(0) = 0 degrees.
        (0.0, 1.0, 0.0),  # atan(0 / z') = 0 for z' > 0, giving zero mean.
        (30.0, 0.0, 0.0),  # As X -> infinity, atan((1-z') sin(beta) / X) -> 0.
        (90.0, 0.0, 0.0),  # As X -> infinity, integral of atan((1-z') / X) -> 0.
        (
            60.0,
            0.5,
            np.degrees(np.sqrt(3) / 2 * np.log(4 / 3)),
            # X = 2, X cos(beta) = 1, so -sqrt(3)/2 ln(3) + sqrt(3) ln(2).
        ),
        (
            90.0,
            0.5,
            np.degrees(np.arctan(0.5) - np.log(5 / 4)),
            # X = 2, so -ln(5) + atan(1/2) + 2 ln(2).
        ),
        (
            90.0,
            1.0,
            np.degrees(np.pi / 4 - np.log(2) / 2),
            # X = 1, so -ln(2)/2 + atan(1) = pi/4 - ln(2)/2.
        ),
        (
            60.0,
            1.0,
            15.0,
            # X = 1, so -sqrt(3)/4 ln(1) + (-1/2)(-pi/6) + (1/2)(pi/6)
            # = pi/6 radians = 30 degrees, divided by 2 for neither term.
        ),
    ],
)
def test_masking_angle_passias_analytical(surface_tilt, gcr, expected):
    actual = masking_angle_passias(surface_tilt, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("surface_tilt", [1.0, 15.0, 30.0, 45.0, 70.0, 89.0])
@pytest.mark.parametrize("gcr", [0.1, 0.25, 0.5, 0.75, 0.95, 1.0])
def test_masking_angle_passias_numerical_integral(surface_tilt, gcr):
    beta = np.radians(surface_tilt)
    nodes, weights = np.polynomial.legendre.leggauss(128)
    z = (nodes + 1) / 2

    # Eq. 8 gives psi(z) = atan((1-z) sin(beta) / (1/GCR - (1-z) cos(beta))).
    angles = np.arctan(
        (1 - z) * np.sin(beta) / (1 / gcr - (1 - z) * np.cos(beta))
    )
    # Mapping [-1, 1] to [0, 1] gives integral = sum(w_i psi(z_i))/2.
    expected = np.degrees(np.dot(weights, angles) / 2)

    actual = masking_angle_passias(surface_tilt, gcr)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_masking_angle_passias_array():
    surface_tilt = np.array([0.0, 60.0, 90.0, np.nan])
    expected = np.array(
        [
            0.0,  # sin(0) = 0, so the integrand is zero.
            np.degrees(np.sqrt(3) / 2 * np.log(4 / 3)),  # sqrt(3) ln(2) - sqrt(3)/2 ln(3).
            np.degrees(np.arctan(0.5) - np.log(5 / 4)),  # atan(1/2) - ln(5) + 2 ln(2).
            np.nan,  # sin(NaN) and cos(NaN) give an undefined integral.
        ]
    )

    actual = masking_angle_passias(surface_tilt, 0.5)
    assert actual.shape == surface_tilt.shape
    np.testing.assert_allclose(
        actual, expected, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_masking_angle_passias_nan_tilt():
    expected = np.nan  # atan((1-z) sin(NaN) / (2 - (1-z) cos(NaN))) = NaN.
    actual = masking_angle_passias(np.nan, 0.5)
    np.testing.assert_equal(actual, expected)
