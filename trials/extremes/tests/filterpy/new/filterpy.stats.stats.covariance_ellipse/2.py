import numpy as np
import pytest

from filterpy.stats.stats import covariance_ellipse


def major_minor(result):
    """Return (major-axis angle, major radius, minor radius)."""
    angle, width, height = result
    if width >= height:
        return angle, width, height
    return angle + np.pi / 2, height, width


def assert_same_axis(got, expected):
    # An ellipse axis is unchanged by a rotation of pi.
    diff = (got - expected + np.pi / 2) % np.pi - np.pi / 2
    assert abs(diff) < 1e-7


def rebuild(result):
    """R(angle) diag(width^2, height^2) R(angle)^T, angle counterclockwise from x."""
    angle, width, height = result
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([width**2, height**2]) @ R.T


def test_returns_three_values():
    result = covariance_ellipse(np.array([[5.0, 2.0], [2.0, 2.0]]))
    assert len(result) == 3


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_correlated_covariance(sign):
    P = np.array([[5.0, sign * 2.0], [sign * 2.0, 2.0]])
    result = covariance_ellipse(P)
    angle, major, minor = major_minor(result)

    # eigenvalues: l^2 - 7l + (10 - 4) = 0 -> l = 6, 1
    np.testing.assert_allclose(major, np.sqrt(6.0), rtol=1e-6)  # sqrt(6)
    np.testing.assert_allclose(minor, 1.0, rtol=1e-6)  # sqrt(1)
    # eigenvector for 6: (5-6)x + sign*2y = 0 -> (2, sign*1)
    assert_same_axis(angle, sign * np.arctan(0.5))
    np.testing.assert_allclose(rebuild(result), P, rtol=1e-6)


@pytest.mark.parametrize("varx, vary", [(9.0, 4.0), (4.0, 9.0)])
def test_diagonal_covariance(varx, vary):
    result = covariance_ellipse(np.array([[varx, 0.0], [0.0, vary]]))
    angle, major, minor = major_minor(result)

    np.testing.assert_allclose(major, 3.0, rtol=1e-6)  # sqrt(9)
    np.testing.assert_allclose(minor, 2.0, rtol=1e-6)  # sqrt(4)
    # major axis is x (0) if varx is larger, otherwise y (pi/2)
    assert_same_axis(angle, 0.0 if varx > vary else np.pi / 2)


def test_isotropic_covariance():
    _, width, height = covariance_ellipse(np.array([[16.0, 0.0], [0.0, 16.0]]))

    np.testing.assert_allclose([width, height], [4.0, 4.0], rtol=1e-6)  # sqrt(16)


def test_default_is_one_deviation():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    np.testing.assert_allclose(
        covariance_ellipse(P), covariance_ellipse(P, deviations=1), rtol=1e-12
    )


def test_multiple_deviations():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    result = covariance_ellipse(P, deviations=3)
    angle, major, minor = major_minor(result)

    np.testing.assert_allclose(major, 3 * np.sqrt(6.0), rtol=1e-6)  # 3*sqrt(6)
    np.testing.assert_allclose(minor, 3.0, rtol=1e-6)  # 3*sqrt(1)
    assert_same_axis(angle, np.arctan(0.5))  # scaling does not rotate
    np.testing.assert_allclose(rebuild(result), 9 * P, rtol=1e-6)  # 3^2 * P


@pytest.mark.parametrize("scale", [1e-24, 1e24])
def test_extreme_scales(scale):
    P = np.array([[5.0, 2.0], [2.0, 2.0]]) * scale
    result = covariance_ellipse(P)
    angle, major, minor = major_minor(result)

    # radii scale with sqrt(scale): 1e-12 or 1e12
    np.testing.assert_allclose(major, np.sqrt(6.0) * np.sqrt(scale), rtol=1e-6)
    np.testing.assert_allclose(minor, 1.0 * np.sqrt(scale), rtol=1e-6)
    assert_same_axis(angle, np.arctan(0.5))  # units do not rotate the ellipse
    np.testing.assert_allclose(rebuild(result), P, rtol=1e-6)


def test_second_call_after_changing_P_in_place():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    covariance_ellipse(P)

    P[0, 1] = P[1, 0] = -2.0
    angle, major, minor = major_minor(covariance_ellipse(P))

    np.testing.assert_allclose(major, np.sqrt(6.0), rtol=1e-6)  # eigenvalue 6
    np.testing.assert_allclose(minor, 1.0, rtol=1e-6)  # eigenvalue 1
    assert_same_axis(angle, -np.arctan(0.5))  # eigenvector (2, -1)


def test_second_call_after_changing_deviations():
    P = np.array([[5.0, 2.0], [2.0, 2.0]])
    covariance_ellipse(P, deviations=1)
    angle, major, minor = major_minor(covariance_ellipse(P, deviations=2))

    np.testing.assert_allclose(major, 2 * np.sqrt(6.0), rtol=1e-6)  # 2*sqrt(6)
    np.testing.assert_allclose(minor, 2.0, rtol=1e-6)  # 2*sqrt(1)
    assert_same_axis(angle, np.arctan(0.5))


# NOT SETTLED: which axis is "width", and should width_radius always be the major axis (angle pointing along it), or may it be the smaller one?
