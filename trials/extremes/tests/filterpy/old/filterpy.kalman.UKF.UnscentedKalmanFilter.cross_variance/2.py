import sys

import numpy as np
import pytest

from filterpy.kalman import JulierSigmaPoints, MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def identity_fx(x, dt):
    return x.copy()


def identity_hx(x):
    return x.copy()


def cv_fx(x, dt):
    return np.array([x[0] + dt * x[1], x[1]])


def position_hx(x):
    return np.array([x[0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def angle_residual(a, b):
    return wrap(np.subtract(a, b))


def angle_add(a, b):
    return wrap(np.add(a, b))


def make_scalar(x=0.0, P=1.0, R=1.0, hx=identity_hx, **kwargs):
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    kf = UnscentedKalmanFilter(1, 1, 1.0, hx=hx, fx=identity_fx,
                               points=points, **kwargs)
    kf.x = np.array([x])
    kf.P = np.array([[P]])
    kf.Q = np.zeros((1, 1))
    kf.R = np.array([[R]])
    return kf


def make_cv(points=None):
    if points is None:
        points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(2, 1, 1.0, hx=position_hx, fx=cv_fx,
                               points=points)
    kf.x = np.array([0.0, 1.0])
    kf.P = np.eye(2)
    kf.Q = np.zeros((2, 2))
    kf.R = np.array([[2.0]])
    return kf


def test_scalar_linear_update():
    kf = make_scalar()
    kf.predict()
    kf.update(np.array([2.0]))
    # S = P + R = 1 + 1 = 2; K = P / S = 0.5; y = 2 - 0 = 2
    np.testing.assert_allclose(kf.y, [2.0], atol=1e-10)
    np.testing.assert_allclose(kf.K, [[0.5]], atol=1e-10)
    # x = 0 + 0.5 * 2 = 1
    np.testing.assert_allclose(kf.x, [1.0], atol=1e-10)
    # P = 1 - 0.5 * 2 * 0.5 = 0.5
    np.testing.assert_allclose(kf.P, [[0.5]], atol=1e-10)


@pytest.mark.parametrize("points", [
    MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0),
    MerweScaledSigmaPoints(2, alpha=0.1, beta=2.0, kappa=1.0),
    JulierSigmaPoints(2, kappa=1.0),
])
def test_linear_two_state_matches_kalman_filter(points):
    kf = make_cv(points)
    kf.predict()
    kf.update(np.array([5.0]))
    # x- = [0 + 1, 1] = [1, 1]; P- = F I F' = [[2, 1], [1, 1]]
    # S = 2 + 2 = 4; K = [2, 1] / 4 = [0.5, 0.25]; y = 5 - 1 = 4
    np.testing.assert_allclose(kf.y, [4.0], atol=1e-8)
    np.testing.assert_allclose(kf.K, [[0.5], [0.25]], atol=1e-8)
    # x = [1 + 0.5*4, 1 + 0.25*4] = [3, 2]
    np.testing.assert_allclose(kf.x, [3.0, 2.0], atol=1e-8)
    # P = P- - K S K' = [[2-1, 1-0.5], [1-0.5, 1-0.25]]
    np.testing.assert_allclose(kf.P, [[1.0, 0.5], [0.5, 0.75]], atol=1e-8)


def test_two_dimensional_measurement():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(2, 2, 1.0, hx=identity_hx, fx=identity_fx,
                               points=points)
    kf.x = np.array([1.0, 2.0])
    kf.P = np.diag([4.0, 9.0])
    kf.Q = np.zeros((2, 2))
    kf.R = np.diag([4.0, 3.0])
    kf.predict()
    kf.update(np.array([3.0, 6.0]))
    # K = diag(4/(4+4), 9/(9+3)) = diag(0.5, 0.75); y = [2, 4]
    np.testing.assert_allclose(kf.K, np.diag([0.5, 0.75]), atol=1e-8)
    # x = [1 + 0.5*2, 2 + 0.75*4] = [2, 5]
    np.testing.assert_allclose(kf.x, [2.0, 5.0], atol=1e-8)
    # P = diag((1-0.5)*4, (1-0.75)*9) = diag(2, 2.25)
    np.testing.assert_allclose(kf.P, np.diag([2.0, 2.25]), atol=1e-8)


def test_nonlinear_measurement_uses_unscented_transform():
    kf = make_scalar(x=1.0, P=1.0, R=2.0, hx=lambda x: x ** 2)
    kf.predict()
    kf.update(np.array([7.0]))
    # lambda = 1*(1+2) - 1 = 2; points 1, 1 +- sqrt(3)
    # Wm = [2/3, 1/6, 1/6]; Wc = [2/3 + 2, 1/6, 1/6]
    # h = 1, 4 +- 2 sqrt(3); mean = 2/3 + 8/6 = 2; y = 7 - 2 = 5
    np.testing.assert_allclose(kf.y, [5.0], atol=1e-10)
    # S = 8/3*1 + (1/6)*32 + 2 = 10; Pxz = 2; K = 0.2
    np.testing.assert_allclose(kf.K, [[0.2]], atol=1e-10)
    # x = 1 + 0.2*5 = 2
    np.testing.assert_allclose(kf.x, [2.0], atol=1e-10)
    # P = 1 - 0.2*10*0.2 = 0.6
    np.testing.assert_allclose(kf.P, [[0.6]], atol=1e-10)


def test_posterior_prior_and_measurement_are_stored():
    kf = make_cv()
    kf.predict()
    z = np.array([5.0])
    kf.update(z)
    np.testing.assert_allclose(kf.z, [5.0])
    # prior: x- = [1, 1], P- = [[2, 1], [1, 1]]
    np.testing.assert_allclose(kf.x_prior, [1.0, 1.0], atol=1e-8)
    np.testing.assert_allclose(kf.P_prior, [[2.0, 1.0], [1.0, 1.0]], atol=1e-8)
    # posterior: x = [3, 2], P = [[1, 0.5], [0.5, 0.75]]
    np.testing.assert_allclose(kf.x_post, [3.0, 2.0], atol=1e-8)
    np.testing.assert_allclose(kf.P_post, [[1.0, 0.5], [0.5, 0.75]], atol=1e-8)


def test_R_argument_is_used_for_this_update():
    kf = make_scalar(R=100.0)
    kf.predict()
    kf.update(np.array([4.0]), R=np.array([[3.0]]))
    # K = 1/(1+3) = 0.25; x = 0.25*4 = 1; P = 1 - 0.25 = 0.75
    np.testing.assert_allclose(kf.x, [1.0], atol=1e-10)
    np.testing.assert_allclose(kf.P, [[0.75]], atol=1e-10)


def test_hx_argument_and_hx_args_are_used():
    def scaled_hx(x, scale):
        return scale * x

    kf = make_scalar()
    kf.predict()
    kf.update(np.array([10.0]), hx=scaled_hx, scale=2.0)
    # S = 2^2*1 + 1 = 5; Pxz = 2; K = 0.4; x = 0.4*10 = 4
    np.testing.assert_allclose(kf.x, [4.0], atol=1e-10)
    # P = 1 - 0.4*5*0.4 = 0.2
    np.testing.assert_allclose(kf.P, [[0.2]], atol=1e-10)


def test_state_add_is_used_to_apply_correction():
    kf = make_scalar(state_add=lambda a, b: a + b + 10.0)
    kf.predict()
    kf.update(np.array([2.0]))
    # x = state_add(0, 0.5*2) = 0 + 1 + 10 = 11
    np.testing.assert_allclose(kf.x, [11.0], atol=1e-10)


def test_z_mean_fn_is_used():
    kf = make_scalar(z_mean_fn=lambda sigmas, Wm: np.dot(Wm, sigmas) + 1.0)
    kf.predict()
    kf.update(np.array([2.0]))
    # z mean = 0 + 1 = 1; y = 2 - 1 = 1
    np.testing.assert_allclose(kf.y, [1.0], atol=1e-10)


@pytest.mark.parametrize("z_deg, expected_y_deg, expected_x_deg", [
    # y = -179 - 179 wraps to 2; x = 179 + 0.5*2 = 180 (same as -180)
    (-179.0, 2.0, 180.0),
    # y = -175 - 179 wraps to 6; x = 179 + 0.5*6 = 182 -> -178
    (-175.0, 6.0, -178.0),
])
def test_angle_residuals_and_state_add(z_deg, expected_y_deg, expected_x_deg):
    kf = make_scalar(x=np.radians(179.0), P=1e-4, R=1e-4,
                     residual_x=angle_residual, residual_z=angle_residual,
                     state_add=angle_add)
    kf.predict()
    kf.update(np.array([np.radians(z_deg)]))
    np.testing.assert_allclose(kf.y, [np.radians(expected_y_deg)], atol=1e-9)
    error = wrap(kf.x - np.radians(expected_x_deg))
    np.testing.assert_allclose(error, [0.0], atol=1e-9)
    # P = 1e-4 - 0.5 * 2e-4 * 0.5 = 5e-5
    np.testing.assert_allclose(kf.P, [[5e-5]], atol=1e-10)


def test_custom_inverse_is_used():
    calls = []

    def recording_inv(M):
        calls.append(np.array(M, copy=True))
        return np.linalg.inv(M)

    kf = make_scalar()
    kf.inv = recording_inv
    kf.predict()
    kf.update(np.array([2.0]))
    assert len(calls) >= 1
    # S = 1 + 1 = 2
    np.testing.assert_allclose(calls[0], [[2.0]], atol=1e-10)


def test_likelihood_is_exp_of_log_likelihood():
    kf = make_scalar()
    kf.predict()
    kf.update(np.array([2.0]))
    # likelihood = exp(log_likelihood), as documented
    assert kf.likelihood == pytest.approx(np.exp(kf.log_likelihood))


def test_likelihood_does_not_underflow_to_zero():
    kf = make_scalar()
    kf.predict()
    kf.update(np.array([1000.0]))
    # documented lower bound: sys.float_info.min
    assert kf.likelihood >= sys.float_info.min


# LOOKS WRONG: state_add is described as a "Function that subtracts two state vectors", I would expect "adds", because its default is np.add and it computes x + K@y.
# LOOKS WRONG: the residual text says "359-1 degreees is 2, not 358", I would expect 359 - 1 to be -2 degrees, because the function computes x - y and the wrapped value of 358 is -2.

# NOT SETTLED: with nonzero additive Q, should update() redraw sigma points from P_prior (including Q) or reuse the points propagated by fx in predict()?
# NOT SETTLED: log_likelihood and mahalanobis have no stated formula; which density and covariance define the first, and is the second the square root of y' S^-1 y or its square?
