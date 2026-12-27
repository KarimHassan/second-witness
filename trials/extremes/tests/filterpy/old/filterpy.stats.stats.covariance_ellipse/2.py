import numpy as np
import pytest

from filterpy.stats.stats import covariance_ellipse


def rebuild(angle, width, height):
    # Covariance of an ellipse whose width radius lies along `angle`
    # (standard mathematical convention: counterclockwise from +x) and whose
    # height radius is perpendicular to it: R @ diag(w^2, h^2) @ R.T
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([width**2, height**2]) @ R.T


def test_returns_three_finite_real_scalars():
    result = covariance_ellipse(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert isinstance(result, tuple)
    assert len(result) == 3
    for value in result:
        assert np.isscalar(value) or np.ndim(value) == 0
        assert np.isrealobj(value)
        assert np.isfinite(value)


def test_identity_has_unit_radii():
    _, width, height = covariance_ellipse(np.eye(2))
    assert width == pytest.approx(1.0)   # 1 * sqrt(1)
    assert height == pytest.approx(1.0)  # 1 * sqrt(1)


def test_isotropic_radii_are_standard_deviations_not_variances():
    _, width, height = covariance_ellipse(np.diag([9.0, 9.0]))
    assert width == pytest.approx(3.0)   # sqrt(9)
    assert height == pytest.approx(3.0)  # sqrt(9)


def test_larger_x_variance_is_axis_aligned():
    angle, width, height = covariance_ellipse(np.diag([16.0, 4.0]))
    assert np.sin(angle) == pytest.approx(0.0, abs=1e-12)  # axis along x: 0 or pi
    assert width == pytest.approx(4.0)   # sqrt(16)
    assert height == pytest.approx(2.0)  # sqrt(4)


def test_larger_y_variance_describes_same_ellipse():
    P = np.diag([4.0, 16.0])
    angle, width, height = covariance_ellipse(P)
    assert sorted([width, height]) == pytest.approx([2.0, 4.0])  # sqrt(4), sqrt(16)
    np.testing.assert_allclose(rebuild(angle, width, height), P, atol=1e-10)


@pytest.mark.parametrize("off_diagonal", [1.0, -1.0])
def test_correlated_covariance_radii_and_orientation(off_diagonal):
    P = np.array([[2.0, off_diagonal], [off_diagonal, 2.0]])
    angle, width, height = covariance_ellipse(P)
    # eigenvalues are 2 +/- 1 = 3, 1, so radii are 1 and sqrt(3)
    assert sorted([width, height]) == pytest.approx([1.0, np.sqrt(3.0)])
    np.testing.assert_allclose(rebuild(angle, width, height), P, atol=1e-10)


def test_rotated_ellipse_at_30_degrees():
    # R(30 deg) @ diag(9, 1) @ R(30 deg).T:
    # xx = 9*3/4 + 1/4 = 7
    # yy = 9/4 + 3/4 = 3
    # xy = (9 - 1) * sqrt(3)/4 = 2*sqrt(3)
    P = np.array([[7.0, 2.0 * np.sqrt(3.0)], [2.0 * np.sqrt(3.0), 3.0]])
    angle, width, height = covariance_ellipse(P)
    assert sorted([width, height]) == pytest.approx([1.0, 3.0])  # sqrt(1), sqrt(9)
    np.testing.assert_allclose(rebuild(angle, width, height), P, atol=1e-10)


def test_default_deviations_is_one():
    P = np.array([[5.0, 2.0], [2.0, 3.0]])
    assert covariance_ellipse(P) == pytest.approx(covariance_ellipse(P, deviations=1))


@pytest.mark.parametrize("deviations", [2, 3, 6])
def test_deviations_scales_radii_linearly(deviations):
    P = np.diag([16.0, 4.0])
    angle, width, height = covariance_ellipse(P, deviations=deviations)
    assert np.sin(angle) == pytest.approx(0.0, abs=1e-12)  # scaling does not rotate
    assert width == pytest.approx(4.0 * deviations)   # deviations * sqrt(16)
    assert height == pytest.approx(2.0 * deviations)  # deviations * sqrt(4)


@pytest.mark.parametrize(
    "P",
    [
        np.array([[1.0, 0.3], [0.3, 0.5]]),
        np.array([[0.5, -0.6], [-0.6, 2.0]]),
        np.array([[1e-4, 2e-5], [2e-5, 3e-4]]),
        np.array([[1e4, -3e3], [-3e3, 5e3]]),
    ],
)
def test_result_reconstructs_covariance(P):
    deviations = 2
    angle, width, height = covariance_ellipse(P, deviations)
    # radii are 2 standard deviations, so the rebuilt matrix is 2^2 * P
    np.testing.assert_allclose(
        rebuild(angle, width, height), 4.0 * P, rtol=1e-8, atol=1e-12
    )


def test_input_is_not_modified():
    P = np.array([[2.0, 1.0], [1.0, 2.0]])
    original = P.copy()
    covariance_ellipse(P, deviations=2)
    np.testing.assert_array_equal(P, original)

# NOT SETTLED: width/height versus major/minor axis: is width_radius always the larger radius, with angle_radians giving the major axis direction?
