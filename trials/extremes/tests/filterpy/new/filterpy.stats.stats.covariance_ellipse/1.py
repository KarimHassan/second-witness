import numpy as np
import pytest

from filterpy.stats.stats import covariance_ellipse


def rebuild_covariance(result, deviations):
    """Covariance described by (angle, width, height).

    Assumes the angle is counterclockwise from the first axis and that the
    width lies along it. It does not assume which of width or height is larger.
    """
    angle, width, height = result
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    variances = np.diag([(width / deviations) ** 2, (height / deviations) ** 2])
    return R @ variances @ R.T


def sorted_radii(result):
    return sorted([result[1], result[2]])


def test_returns_three_values():
    result = covariance_ellipse(np.array([[9.0, 0.0], [0.0, 4.0]]))
    assert len(result) == 3


def test_diagonal_default_is_one_standard_deviation():
    P = np.array([[9.0, 0.0], [0.0, 4.0]])
    result = covariance_ellipse(P)
    # radii: sqrt(4) = 2, sqrt(9) = 3
    np.testing.assert_allclose(sorted_radii(result), [2.0, 3.0], rtol=1e-6)
    # zero off-diagonals need an absolute tolerance
    np.testing.assert_allclose(rebuild_covariance(result, 1), P, atol=1e-9)


def test_diagonal_with_larger_second_variance():
    P = np.array([[4.0, 0.0], [0.0, 25.0]])
    result = covariance_ellipse(P)
    # radii: sqrt(4) = 2, sqrt(25) = 5
    np.testing.assert_allclose(sorted_radii(result), [2.0, 5.0], rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(result, 1), P, atol=1e-9)


@pytest.mark.parametrize("deviations", [1, 2, 3, 6])
def test_radii_scale_with_deviations(deviations):
    P = np.array([[5.0, 3.0], [3.0, 5.0]])
    result = covariance_ellipse(P, deviations)
    # eigenvalues: 5 - 3 = 2, 5 + 3 = 8; radii: deviations * sqrt(2), deviations * sqrt(8)
    expected = [deviations * np.sqrt(2.0), deviations * np.sqrt(8.0)]
    np.testing.assert_allclose(sorted_radii(result), expected, rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(result, deviations), P, rtol=1e-6)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rotated_ellipse_orientation(sign):
    # variances 16 and 4 rotated by +/-30 degrees:
    # Pxx = 16*3/4 + 4*1/4 = 13
    # Pyy = 16*1/4 + 4*3/4 = 7
    # Pxy = +/-(16 - 4) * sqrt(3)/4 = +/-3*sqrt(3)
    pxy = sign * 3.0 * np.sqrt(3.0)
    P = np.array([[13.0, pxy], [pxy, 7.0]])
    result = covariance_ellipse(P)
    # radii: sqrt(4) = 2, sqrt(16) = 4
    np.testing.assert_allclose(sorted_radii(result), [2.0, 4.0], rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(result, 1), P, rtol=1e-6)


def test_isotropic_covariance_is_a_circle():
    result = covariance_ellipse(np.array([[7.0, 0.0], [0.0, 7.0]]), 2)
    # both radii: 2 * sqrt(7)
    expected = [2 * np.sqrt(7.0), 2 * np.sqrt(7.0)]
    np.testing.assert_allclose(sorted_radii(result), expected, rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-24, 1e24])
def test_very_small_and_very_large_covariance(scale):
    P = np.array([[5.0, 3.0], [3.0, 5.0]]) * scale
    result = covariance_ellipse(P, 3)
    # radii: 3 * sqrt(2 * scale), 3 * sqrt(8 * scale)
    expected = [3 * np.sqrt(2.0 * scale), 3 * np.sqrt(8.0 * scale)]
    np.testing.assert_allclose(sorted_radii(result), expected, rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(result, 3), P, rtol=1e-6)


def test_second_call_with_changed_deviations():
    P = np.array([[13.0, 3.0 * np.sqrt(3.0)], [3.0 * np.sqrt(3.0), 7.0]])
    first = covariance_ellipse(P, 1)
    second = covariance_ellipse(P, 3)
    # first radii: 1*2 = 2, 1*4 = 4
    np.testing.assert_allclose(sorted_radii(first), [2.0, 4.0], rtol=1e-6)
    # second radii: 3*2 = 6, 3*4 = 12
    np.testing.assert_allclose(sorted_radii(second), [6.0, 12.0], rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(second, 3), P, rtol=1e-6)


def test_second_call_after_changing_matrix_in_place():
    P = np.array([[5.0, 3.0], [3.0, 5.0]])
    covariance_ellipse(P)
    P[0, 1] = P[1, 0] = -4.0
    result = covariance_ellipse(P)
    # eigenvalues: 5 - 4 = 1, 5 + 4 = 9; radii: 1, 3
    np.testing.assert_allclose(sorted_radii(result), [1.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(rebuild_covariance(result, 1), P, rtol=1e-6)


# NOT SETTLED: the documentation does not say which radius is "width", so these tests accept either order of size; is width always the major axis, or the axis nearest the first variable?
# NOT SETTLED: the angle's reference axis, direction and range are not stated, and these tests assume counterclockwise from the first axis to the width axis; is that what is meant?
