import numpy as np
import pytest

from filterpy.kalman import JulierSigmaPoints, MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


# Expected value, following Wan and Van der Merwe:
#   Pxz = sum_i Wc[i] * residual_x(sigmas_f[i], x) * residual_z(sigmas_h[i], z)^T

X = np.array([1.0, 2.0])
Z = np.array([10.0, 20.0, 30.0])

# rows minus X: [0,0], [1,0], [0,2], [-1,0], [0,-2]
SIGMAS_F = np.array([[1.0, 2.0],
                     [2.0, 2.0],
                     [1.0, 4.0],
                     [0.0, 2.0],
                     [1.0, 0.0]])

# rows minus Z: [6,6,6], [1,2,3], [4,5,6], [-3,-2,-1], [2,1,0]
SIGMAS_H = np.array([[16.0, 26.0, 36.0],
                     [11.0, 22.0, 33.0],
                     [14.0, 25.0, 36.0],
                     [7.0, 18.0, 29.0],
                     [12.0, 21.0, 30.0]])

# Julier, n=2, kappa=1: W0 = 1/3, other weights = 1/6
# row 0: 1*[1,2,3] + (-1)*[-3,-2,-1] = [4,4,4]; times 1/6
# row 1: 2*[4,5,6] + (-2)*[2,1,0] = [4,8,12]; times 1/6
EXPECTED = np.array([[4 / 6, 4 / 6, 4 / 6],
                     [4 / 6, 8 / 6, 12 / 6]])


def make_filter(points, dim_x=2, dim_z=3, **kwargs):
    return UnscentedKalmanFilter(dim_x=dim_x, dim_z=dim_z, dt=1.0,
                                 hx=lambda x: x, fx=lambda x, dt: x,
                                 points=points, **kwargs)


def julier_filter():
    return make_filter(JulierSigmaPoints(2, kappa=1.0))


def check(got, expected):
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_weighted_sum_of_outer_products():
    got = julier_filter().cross_variance(X, Z, SIGMAS_F, SIGMAS_H)
    check(got, EXPECTED)


def test_center_point_contributes_when_it_differs_from_x():
    sigmas_f = SIGMAS_F.copy()
    sigmas_f[0] = [2.0, 3.0]  # minus X = [1,1]
    got = julier_filter().cross_variance(X, Z, sigmas_f, SIGMAS_H)
    # EXPECTED + (1/3) * [1,1]^T [6,6,6] = EXPECTED + 2
    check(got, EXPECTED + 2.0)


def test_uses_covariance_weights_not_mean_weights():
    # n=2, alpha=1, beta=2, kappa=1: lambda = 1*(2+1) - 2 = 1
    # Wm0 = 1/3, Wc0 = 1/3 + (1 - 1 + 2) = 7/3, other weights = 1/6
    kf = make_filter(MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0))
    sigmas_f = SIGMAS_F.copy()
    sigmas_f[0] = [2.0, 3.0]  # minus X = [1,1]
    got = kf.cross_variance(X, Z, sigmas_f, SIGMAS_H)
    # EXPECTED + (7/3) * 6 = EXPECTED + 14
    check(got, EXPECTED + 14.0)


def test_uses_the_x_and_z_arguments_not_filter_state():
    kf = julier_filter()
    kf.x = np.array([100.0, -100.0])
    got = kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H)
    check(got, EXPECTED)


@pytest.mark.parametrize("scale_x, scale_z", [
    (1e-12, 1e-12),  # result of order 1e-24
    (1e12, 1e12),    # result of order 1e24
    (1e-12, 1e12),   # result of order 1
    (1e12, 1e-12),   # result of order 1
])
def test_scales_with_units_of_state_and_measurement(scale_x, scale_z):
    got = julier_filter().cross_variance(
        X * scale_x, Z * scale_z, SIGMAS_F * scale_x, SIGMAS_H * scale_z)
    # Pxz is bilinear in the deviations: EXPECTED * scale_x * scale_z
    check(got, EXPECTED * (scale_x * scale_z))


def test_custom_residuals_are_used_for_angles():
    def wrap(a, b):
        return (a - b + 180.0) % 360.0 - 180.0

    # n=1, kappa=2: W0 = 2/3, other weights = 1/6
    kf = make_filter(JulierSigmaPoints(1, kappa=2.0), dim_x=1, dim_z=1,
                     residual_x=wrap, residual_z=wrap)
    got = kf.cross_variance(np.array([359.0]), np.array([1.0]),
                            np.array([[359.0], [1.0], [357.0]]),
                            np.array([[1.0], [3.0], [359.0]]))
    # deviations x: 0, 2, -2; z: 0, 2, -2
    # (1/6)*(2*2) + (1/6)*((-2)*(-2)) = 8/6
    check(got, np.array([[8 / 6]]))


def test_residual_x_and_residual_z_are_not_interchanged():
    kf = make_filter(JulierSigmaPoints(2, kappa=1.0),
                     residual_x=lambda a, b: 2.0 * (a - b),
                     residual_z=lambda a, b: np.array([1.0, 10.0, 100.0]) * (a - b))
    got = kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H)
    # each column j is EXPECTED[:, j] * 2 * [1,10,100][j]
    check(got, EXPECTED * np.array([2.0, 20.0, 200.0]))


def test_second_call_with_new_inputs():
    kf = julier_filter()
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)

    sigmas_f = X + 3.0 * (SIGMAS_F - X)
    got = kf.cross_variance(X, Z, sigmas_f, SIGMAS_H)
    # state deviations tripled: 3 * EXPECTED
    check(got, 3.0 * EXPECTED)


def test_second_call_with_different_measurement_size():
    kf = julier_filter()
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)

    got = kf.cross_variance(X, Z[:1], SIGMAS_F, SIGMAS_H[:, :1])
    # first column of EXPECTED: [[4/6], [4/6]]
    check(got, EXPECTED[:, :1])


# LOOKS WRONG: "359-1 degreees is 2, not 358", I would expect -2 (equivalently, 1-359 is 2), because 359 - 1 = 358, which wraps to 358 - 360 = -2.
# LOOKS WRONG: state_add is a "Function that subtracts two state vectors", I would expect it to add them, because its default is np.add and it computes x + K@y.
# LOOKS WRONG: the residual example returns the scalar a[0] - b[0], I would expect a vector the size of the state or measurement, because a and b are described as vectors and other components would be lost.
