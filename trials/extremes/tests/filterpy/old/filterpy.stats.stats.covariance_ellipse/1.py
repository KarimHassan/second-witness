import numpy as np
import pytest

from filterpy.stats.stats import covariance_ellipse


def rebuild(angle, width, height):
    """Covariance of an ellipse whose width axis is at `angle` (radians,
    counterclockwise from +x) with the given radii."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([width**2, height**2]) @ R.T


def test_returns_three_finite_real_values():
    result = covariance_ellipse(np.array([[5.0, 2.0], [2.0, 2.0]]))
    assert isinstance(result, tuple)
    assert len(result) == 3
    for value in result:
        assert np.isrealobj(value)
        assert np.isfinite(value)


def test_identity_gives_unit_circle():
    _, width, height = covariance_ellipse(np.eye(2))
    assert width == pytest.approx(1.0)   # 1 * sqrt(1) = 1
    assert height == pytest.approx(1.0)  # 1 * sqrt(1) = 1


@pytest.mark.parametrize("P", [
    np.array([[9.0, 0.0], [0.0, 4.0]]),
    np.array([[4.0, 0.0], [0.0, 9.0]]),
])
def test_diagonal_radii_are_standard_deviations(P):
    angle, width, height = covariance_ellipse(P)
    # radii are sqrt(9) = 3 and sqrt(4) = 2, in either order
    assert sorted([width, height]) == pytest.approx([2.0, 3.0])
    # the axes must lie so that the original matrix is recovered
    np.testing.assert_allclose(rebuild(angle, width, height), P, atol=1e-10)


def test_positive_correlation():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    angle, width, height = covariance_ellipse(P)
    # trace = 7, det = 10 - 4 = 6, so eigenvalues are 6 and 1
    # radii are sqrt(1) = 1 and sqrt(6)
    assert sorted([width, height]) == pytest.approx([1.0, np.sqrt(6.0)])
    # eigenvector for 6: (5-6)x + 2y = 0 -> (2, 1), angle = atan(1/2)
    major = angle if width >= height else angle + np.pi / 2
    # an axis has no sense of direction, so compare modulo pi using 2*angle
    expected = np.arctan(0.5)
    assert np.cos(2 * major) == pytest.approx(np.cos(2 * expected))
    assert np.sin(2 * major) == pytest.approx(np.sin(2 * expected))


def test_negative_correlation():
    P = np.array([[2.0, -1.0], [-1.0, 2.0]])
    angle, width, height = covariance_ellipse(P)
    # eigenvalues are 2 + 1 = 3 and 2 - 1 = 1
    assert sorted([width, height]) == pytest.approx([1.0, np.sqrt(3.0)])
    # eigenvector for 3 is (1, -1), angle = -pi/4
    major = angle if width >= height else angle + np.pi / 2
    assert np.cos(2 * major) == pytest.approx(0.0, abs=1e-10)  # cos(-pi/2) = 0
    assert np.sin(2 * major) == pytest.approx(-1.0)            # sin(-pi/2) = -1


def test_default_is_one_standard_deviation():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    assert covariance_ellipse(P) == pytest.approx(
        covariance_ellipse(P, deviations=1))


@pytest.mark.parametrize("deviations", [2, 3, 6])
def test_deviations_scale_radii_but_not_angle(deviations):
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    angle, width, height = covariance_ellipse(P, deviations=deviations)
    # radii are deviations * sqrt(1) and deviations * sqrt(6)
    assert sorted([width, height]) == pytest.approx(
        [deviations * 1.0, deviations * np.sqrt(6.0)])
    # rebuilt matrix is deviations**2 * P
    np.testing.assert_allclose(
        rebuild(angle, width, height), deviations**2 * P, atol=1e-9)


@pytest.mark.parametrize("P", [
    np.array([[1.0, 0.9], [0.9, 1.0]]),
    np.array([[1.0, -0.3], [-0.3, 4.0]]),
    np.array([[10.0, 3.0], [3.0, 2.0]]),
    np.array([[0.04, 0.01], [0.01, 0.09]]),
    np.array([[2500.0, -600.0], [-600.0, 400.0]]),
])
def test_ellipse_represents_the_covariance(P):
    angle, width, height = covariance_ellipse(P)
    assert width > 0
    assert height > 0
    np.testing.assert_allclose(
        rebuild(angle, width, height), P, rtol=1e-9, atol=1e-12)


def test_input_is_not_modified():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    original = P.copy()
    covariance_ellipse(P, deviations=2)
    np.testing.assert_array_equal(P, original)

# NOT SETTLED: which axis is "width": should width_radius always be the major semi-axis (with angle pointing along it), or can it be the minor one, for example the x-axis spread when y varies more?
