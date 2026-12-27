import numpy as np
import pytest

from filterpy.kalman import MerweScaledSigmaPoints, JulierSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter

# Formula (Wan and Van der Merwe):
#   Pxz = sum_i Wc[i] * (sigmas_f[i] - x) (sigmas_h[i] - z)^T
#
# Merwe weights for n=2, alpha=1, beta=2, kappa=1:
#   lambda = 1^2*(2+1) - 2 = 1
#   Wm0 = 1/(2+1) = 1/3
#   Wc0 = 1/3 + (1 - 1^2 + 2) = 7/3
#   Wi  = 1/(2*(2+1)) = 1/6

X = np.array([1.0, 2.0])
Z = np.array([3.0])
SIGMAS_F = np.array([[2.0, 4.0],
                     [3.0, 2.0],
                     [1.0, 5.0],
                     [0.0, 2.0],
                     [1.0, -1.0]])
# SIGMAS_F - X = [1,2], [2,0], [0,3], [-1,0], [0,-3]
SIGMAS_H = np.array([[5.0], [4.0], [6.0], [1.0], [0.0]])
# SIGMAS_H - Z = 2, 1, 3, -2, -3

# [0]: 7/3*1*2 + 1/6*(2*1 + 0*3 + (-1)*(-2) + 0*(-3)) = 14/3 + 2/3 = 16/3
# [1]: 7/3*2*2 + 1/6*(0*1 + 3*3 + 0*(-2) + (-3)*(-3)) = 28/3 + 3 = 37/3
EXPECTED = np.array([[16.0 / 3.0], [37.0 / 3.0]])


def make_filter(dim_z=1, points=None, **kwargs):
    if points is None:
        points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    return UnscentedKalmanFilter(
        dim_x=2, dim_z=dim_z, dt=1.0,
        hx=lambda x: x[:dim_z], fx=lambda x, dt: x,
        points=points, **kwargs)


def check(got, expected):
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_cross_variance_scalar_measurement():
    check(make_filter().cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)


def test_cross_variance_uses_julier_weights():
    # n=2, kappa=1: W0 = 1/3, Wi = 1/6
    kf = make_filter(points=JulierSigmaPoints(2, kappa=1.0))
    # [0]: 1/3*1*2 + 2/3 = 4/3
    # [1]: 1/3*2*2 + 3 = 13/3
    expected = np.array([[4.0 / 3.0], [13.0 / 3.0]])
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), expected)


def test_cross_variance_vector_measurement_shape_and_values():
    z = np.array([3.0, 0.0, -1.0])
    sigmas_h = np.array([[5.0, 1.0, -1.0],
                         [4.0, 0.0, 1.0],
                         [6.0, 0.0, -1.0],
                         [1.0, 2.0, -1.0],
                         [0.0, 0.0, 0.0]])
    # residuals: [2,1,0], [1,0,2], [3,0,0], [-2,2,0], [-3,0,1]
    expected = np.array([
        # 16/3 (as above); 7/3*1*1 + 1/6*((-1)*2) = 2; 1/6*(2*2 + 0*1) = 2/3
        [16.0 / 3.0, 2.0, 2.0 / 3.0],
        # 37/3 (as above); 7/3*2*1 = 14/3; 1/6*((-3)*1) = -1/2
        [37.0 / 3.0, 14.0 / 3.0, -0.5],
    ])
    kf = make_filter(dim_z=3)
    check(kf.cross_variance(X, z, SIGMAS_F, sigmas_h), expected)


@pytest.mark.parametrize("sx, sz", [
    (1e-6, 1e-6),    # result about 1e-12
    (1e6, 1e6),      # result about 1e12
    (1e-12, 1.0),    # tiny state units
    (1.0, 1e12),     # huge measurement units
])
def test_cross_variance_scales_with_units(sx, sz):
    # residuals scale by sx and sz, so Pxz = sx*sz*[16/3, 37/3]
    got = make_filter().cross_variance(
        X * sx, Z * sz, SIGMAS_F * sx, SIGMAS_H * sz)
    check(got, EXPECTED * (sx * sz))


def test_cross_variance_uses_arguments_not_filter_state():
    kf = make_filter()
    kf.x = np.array([100.0, -100.0])
    kf.P = np.eye(2) * 50.0
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)


def test_cross_variance_second_call_with_new_means():
    kf = make_filter()
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)
    x2 = np.array([0.0, 2.0])
    # dx = [2,2], [3,0], [1,3], [0,0], [1,-3]; dz = 2, 1, 3, -2, -3
    # [0]: 7/3*2*2 + 1/6*(3*1 + 1*3 + 0 + 1*(-3)) = 28/3 + 1/2 = 59/6
    # [1]: 7/3*2*2 + 1/6*(0 + 3*3 + 0 + (-3)*(-3)) = 28/3 + 3 = 37/3
    expected = np.array([[59.0 / 6.0], [37.0 / 3.0]])
    check(kf.cross_variance(x2, Z, SIGMAS_F, SIGMAS_H), expected)


def test_cross_variance_second_call_with_new_sigmas():
    kf = make_filter()
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H), EXPECTED)
    # new measurement residuals are 2*sigmas_h - 3 = 7, 5, 9, -1, -3
    # [0]: 7/3*1*7 + 1/6*(2*5 + 0 + (-1)*(-1) + 0) = 49/3 + 11/6 = 109/6
    # [1]: 7/3*2*7 + 1/6*(0 + 3*9 + 0 + (-3)*(-3)) = 98/3 + 6 = 116/3
    expected = np.array([[109.0 / 6.0], [116.0 / 3.0]])
    check(kf.cross_variance(X, Z, SIGMAS_F, SIGMAS_H * 2.0), expected)


def test_cross_variance_uses_custom_residuals():
    def wrap(d):
        return (d + 180.0) % 360.0 - 180.0

    def residual_x(a, b):
        y = a - b
        y[0] = wrap(y[0])
        return y

    def residual_z(a, b):
        return wrap(a - b)

    kf = make_filter(residual_x=residual_x, residual_z=residual_z)
    x = np.array([359.0, 10.0])
    z = np.array([1.0])
    sigmas_f = np.array([[1.0, 11.0],
                         [3.0, 10.0],
                         [359.0, 13.0],
                         [357.0, 10.0],
                         [359.0, 7.0]])
    sigmas_h = np.array([[359.0], [3.0], [1.0], [357.0], [1.0]])
    # dx = [2,1], [4,0], [0,3], [-2,0], [0,-3]; dz = -2, 2, 0, -4, 0
    # [0]: 7/3*2*(-2) + 1/6*(4*2 + 0 + (-2)*(-4) + 0) = -28/3 + 8/3 = -20/3
    # [1]: 7/3*1*(-2) + 1/6*(0 + 0 + 0 + 0) = -14/3
    expected = np.array([[-20.0 / 3.0], [-14.0 / 3.0]])
    check(kf.cross_variance(x, z, sigmas_f, sigmas_h), expected)


# LOOKS WRONG: "359-1 degreees is 2, not 358", I would expect the wrapped difference 359-1 to be -2, because 359 degrees lies 2 degrees behind 1 degree.
# LOOKS WRONG: state_add is a "Function that subtracts two state vectors", I would expect "adds", because its default is np.add and it computes x + K@y.
# LOOKS WRONG: the residual example returns the scalar a[0] - b[0], I would expect a vector of state or measurement differences, because the text says x and y are vectors, not scalars.
