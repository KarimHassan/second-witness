import numpy as np
import pytest

from filterpy.kalman.CubatureKalmanFilter import ckf_transform

# Convention used throughout: each ROW of Xs is one cubature point, so Xs has
# shape (2n, n). Cubature points carry equal weights 1/m (m = number of points):
#   mean = (1/m) * sum(X_i)
#   cov  = (1/m) * sum((X_i - mean)(X_i - mean)^T) + Q
# The mean is flattened before comparison, so (n,) and (n, 1) are both accepted.


def check(Xs, Q, expected_mean, expected_cov):
    mean, cov = ckf_transform(Xs, Q)
    mean = np.asarray(mean)
    cov = np.asarray(cov)
    n = Xs.shape[1]
    assert mean.size == n
    assert cov.shape == (n, n)
    np.testing.assert_allclose(mean.ravel(), expected_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cov, expected_cov, rtol=1e-10, atol=1e-10)


def test_one_dimensional_points():
    Xs = np.array([[1.0], [5.0]])
    Q = np.array([[0.5]])
    # mean = (1 + 5) / 2 = 3
    # cov = ((-2)^2 + 2^2) / 2 + 0.5 = 4 + 0.5 = 4.5
    check(Xs, Q, [3.0], [[4.5]])


def test_two_dimensional_axis_aligned_points_with_full_noise():
    Xs = np.array([[3.0, 2.0], [1.0, 6.0], [-1.0, 2.0], [1.0, -2.0]])
    Q = np.array([[1.0, 0.5], [0.5, 2.0]])
    # mean = ((3+1-1+1)/4, (2+6+2-2)/4) = (1, 2)
    # deviations: (2,0), (0,4), (-2,0), (0,-4)
    # xx = (4+4)/4 = 2, yy = (16+16)/4 = 8, xy = 0
    # cov + Q = [[2+1, 0+0.5], [0+0.5, 8+2]]
    check(Xs, Q, [1.0, 2.0], [[3.0, 0.5], [0.5, 10.0]])


def test_correlated_points_without_noise():
    Xs = np.array([[1.0, 1.0], [2.0, 3.0], [-1.0, -1.0], [-2.0, -3.0]])
    Q = np.zeros((2, 2))
    # mean = (0, 0)
    # xx = (1+4+1+4)/4 = 2.5
    # yy = (1+9+1+9)/4 = 5
    # xy = (1+6+1+6)/4 = 3.5
    check(Xs, Q, [0.0, 0.0], [[2.5, 3.5], [3.5, 5.0]])


def test_asymmetric_point_set():
    Xs = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 8.0], [0.0, 0.0]])
    Q = np.eye(2)
    # mean = (4/4, 8/4) = (1, 2)
    # deviations: (-1,-2), (3,-2), (-1,6), (-1,-2)
    # xx = (1+9+1+1)/4 = 3
    # yy = (4+4+36+4)/4 = 12
    # xy = (2-6-6+2)/4 = -2
    # cov + I = [[4, -2], [-2, 13]]
    check(Xs, Q, [1.0, 2.0], [[4.0, -2.0], [-2.0, 13.0]])


def test_cubature_points_recover_the_generating_moments():
    x = np.array([1.0, -2.0, 3.0])
    L = np.array([[2.0, 0.0, 0.0],
                  [1.0, 3.0, 0.0],
                  [-1.0, 0.5, 1.5]])
    Q = np.diag([0.1, 0.2, 0.3])
    n = 3
    offsets = np.sqrt(n) * L.T  # row i is sqrt(n) * column i of L
    Xs = np.vstack((x + offsets, x - offsets))
    # mean = x because the offsets cancel in pairs
    # cov = (1/6) * 2 * 3 * L L^T = L L^T
    # L L^T = [[4, 2, -2],
    #          [2, 1+9, -1+1.5],
    #          [-2, -1+1.5, 1+0.25+2.25]]
    expected = np.array([[4.1, 2.0, -2.0],
                         [2.0, 10.2, 0.5],
                         [-2.0, 0.5, 3.8]])
    # diagonal includes Q: 4+0.1, 10+0.2, 3.5+0.3
    check(Xs, Q, x, expected)


@pytest.mark.parametrize("shift", [[10.0, -20.0], [-3.5, 7.25]])
def test_shifting_points_moves_mean_but_not_covariance(shift):
    Xs = np.array([[1.0, 1.0], [2.0, 3.0], [-1.0, -1.0], [-2.0, -3.0]])
    Q = np.eye(2)
    # original mean = (0, 0), so shifted mean = shift
    # cov = [[2.5, 3.5], [3.5, 5]] + I = [[3.5, 3.5], [3.5, 6]]
    check(Xs + np.array(shift), Q, shift, [[3.5, 3.5], [3.5, 6.0]])


def test_point_order_does_not_matter():
    Xs = np.array([[0.0, 8.0], [0.0, 0.0], [0.0, 0.0], [4.0, 0.0]])
    Q = np.eye(2)
    # same points as the asymmetric case, reordered:
    # mean = (1, 2), cov + I = [[4, -2], [-2, 13]]
    check(Xs, Q, [1.0, 2.0], [[4.0, -2.0], [-2.0, 13.0]])


# NOT SETTLED: the layout of Xs is not stated (these tests assume one point per row), so is it (number of points, state dimension) or the transpose?
# NOT SETTLED: the shape of the returned mean is not stated (these tests accept either), so should it be (n,) or an (n, 1) column vector?
