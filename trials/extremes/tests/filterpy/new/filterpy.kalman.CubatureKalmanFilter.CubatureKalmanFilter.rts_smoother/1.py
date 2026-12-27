import numpy as np
import pytest
from numpy.testing import assert_allclose

from filterpy.kalman.CubatureKalmanFilter import CubatureKalmanFilter


F = np.array([[1.0, 1.0], [0.0, 1.0]])


def hx(x):
    return x[:1]


def identity(x, dt):
    return x


def linear_2d(x, dt):
    return F @ x


def drift(x, dt, u):
    return x + u * dt


def make(fx, dim_x=1, q=1.0, dt=0.5, **kwargs):
    ckf = CubatureKalmanFilter(dim_x=dim_x, dim_z=1, dt=dt, hx=hx, fx=fx, **kwargs)
    ckf.Q = np.eye(dim_x) * q
    return ckf


def data_1d():
    Xs = np.array([[1.0], [2.0], [4.0]])
    Ps = np.array([[[2.0]], [[1.0]], [[0.5]]])
    return Xs, Ps


def data_2d(s=1.0):
    Xs = np.array([[0.0, 1.0], [2.0, 1.0]]) * s
    Ps = np.array([np.eye(2), np.eye(2)]) * s**2
    return Xs, Ps


# Random walk, Q = 1.
# k=1: Pp = 1+1 = 2, K = 1/2, x = 2 + (4-2)/2 = 3, P = 1 + (0.5-2)/4 = 5/8
# k=0: Pp = 2+1 = 3, K = 2/3, x = 1 + (2/3)(3-1) = 7/3,
#      P = 2 + (4/9)(5/8-3) = 17/18
X_WALK = np.array([[7 / 3], [3.0], [4.0]])
P_WALK = np.array([[[17 / 18]], [[5 / 8]], [[0.5]]])
K_WALK = np.array([[[2 / 3]], [[1 / 2]]])

# 2D constant velocity, Q = I, P0 = P1 = I.
# xp = F x0 = [1, 1]
# Pp = F F' + I = [[3, 1], [1, 2]], cross = F' = [[1, 0], [1, 1]]
# K = cross Pp^-1 = [[2, -1], [1, 2]] / 5
K_2D = np.array([[0.4, -0.2], [0.2, 0.4]])
# x0 = [0, 1] + K ([2, 1] - [1, 1]) = [0.4, 1.2]
X0_2D = np.array([0.4, 1.2])
# P0 = I + K (I - Pp) K' = I + [[-0.2, -0.2], [-0.2, -0.4]]
P0_2D = np.array([[0.8, -0.2], [-0.2, 0.6]])


def test_random_walk_values():
    Xs, Ps = data_1d()
    x, P, K = make(identity).rts_smoother(Xs, Ps)
    assert_allclose(x, X_WALK, rtol=1e-9)
    assert_allclose(P, P_WALK, rtol=1e-9)
    assert_allclose(K[:2], K_WALK, rtol=1e-9)


def test_return_shapes():
    Xs, Ps = data_1d()
    x, P, K = make(identity).rts_smoother(Xs, Ps)
    assert x.shape == (3, 1)
    assert P.shape == (3, 1, 1)
    assert len(K) == 3


def test_2d_linear_values():
    Xs, Ps = data_2d()
    x, P, K = make(linear_2d, dim_x=2).rts_smoother(Xs, Ps)
    assert_allclose(x[0], X0_2D, rtol=1e-9)
    assert_allclose(P[0], P0_2D, rtol=1e-9)
    assert_allclose(K[0], K_2D, rtol=1e-9)
    # last step has no future data: smoothed equals filtered
    assert_allclose(x[1], [2.0, 1.0], rtol=1e-12)
    assert_allclose(P[1], np.eye(2), rtol=1e-12)


def test_column_vector_means():
    Xs, Ps = data_2d()
    x, P, K = make(linear_2d, dim_x=2).rts_smoother(Xs.reshape(2, 2, 1), Ps)
    assert x.shape == (2, 2, 1)
    assert_allclose(x[0], X0_2D.reshape(2, 1), rtol=1e-9)
    assert_allclose(P[0], P0_2D, rtol=1e-9)
    assert_allclose(K[0], K_2D, rtol=1e-9)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_extreme_scales(s):
    Xs, Ps = data_2d(s)
    x, P, K = make(linear_2d, dim_x=2, q=s**2).rts_smoother(Xs, Ps)
    # means scale by s, covariances by s^2, gain is dimensionless
    assert_allclose(x[0], X0_2D * s, rtol=1e-6, atol=0)
    assert_allclose(P[0], P0_2D * s**2, rtol=1e-6, atol=0)
    assert_allclose(K[0], K_2D, rtol=1e-6, atol=0)


def test_nonlinear_cubature_points():
    ckf = make(lambda x, dt: x**2)
    Xs = np.array([[1.0], [4.0]])
    Ps = np.array([[[1.0]], [[1.0]]])
    x, P, K = ckf.rts_smoother(Xs, Ps)
    # points 1 +/- 1 = {2, 0}, f = {4, 0}, xp = 2, Pp = 4 + 1 = 5
    # cross = (1*2 + (-1)(-2))/2 = 2, K = 2/5
    assert_allclose(K[0], [[0.4]], rtol=1e-9)
    # x = 1 + 0.4 (4-2) = 1.8
    assert_allclose(x[0], [1.8], rtol=1e-9)
    # P = 1 + 0.16 (1-5) = 0.36
    assert_allclose(P[0], [[0.36]], rtol=1e-9)


def test_default_dt_and_fx_args():
    Xs, Ps = data_1d()
    x, P, _ = make(drift).rts_smoother(Xs, Ps, fx_args=(2.0,))
    # shift = u*dt = 2*0.5 = 1
    # k=1: x = 2 + (4-3)/2 = 2.5; k=0: x = 1 + (2/3)(2.5-2) = 4/3
    assert_allclose(x, [[4 / 3], [2.5], [4.0]], rtol=1e-9)
    assert_allclose(P, P_WALK, rtol=1e-9)


@pytest.mark.parametrize("dts", [2.0, [2.0, 2.0, 2.0]])
def test_dts_overrides_constructor_dt(dts):
    Xs, Ps = data_1d()
    x, _, _ = make(drift).rts_smoother(Xs, Ps, dts=dts, fx_args=(2.0,))
    # shift = 2*2 = 4
    # k=1: x = 2 + (4-6)/2 = 1; k=0: x = 1 + (2/3)(1-5) = -5/3
    assert_allclose(x, [[-5 / 3], [1.0], [4.0]], rtol=1e-9)


def test_qs_overrides_self_q():
    Xs, Ps = data_1d()
    ckf = make(identity, q=100.0)
    x, P, K = ckf.rts_smoother(Xs, Ps, Qs=[np.eye(1)] * 3)
    assert_allclose(x, X_WALK, rtol=1e-9)
    assert_allclose(P, P_WALK, rtol=1e-9)
    assert_allclose(K[:2], K_WALK, rtol=1e-9)


def test_second_call_after_changing_q():
    Xs, Ps = data_1d()
    ckf = make(identity)
    ckf.rts_smoother(Xs, Ps)
    ckf.Q = np.eye(1) * 2.0
    x, P, K = ckf.rts_smoother(Xs, Ps)
    # k=1: Pp = 3, K = 1/3, x = 2 + 2/3 = 8/3, P = 1 + (0.5-3)/9 = 13/18
    # k=0: Pp = 4, K = 1/2, x = 1 + (8/3-1)/2 = 11/6,
    #      P = 2 + (13/18-4)/4 = 85/72
    assert_allclose(x, [[11 / 6], [8 / 3], [4.0]], rtol=1e-9)
    assert_allclose(P, [[[85 / 72]], [[13 / 18]], [[0.5]]], rtol=1e-9)
    assert_allclose(K[:2], [[[1 / 2]], [[1 / 3]]], rtol=1e-9)


def test_second_call_with_new_data():
    Xs, Ps = data_1d()
    ckf = make(identity)
    ckf.rts_smoother(Xs, Ps)
    x, P, _ = ckf.rts_smoother(Xs * 10, Ps)
    # means are linear in Xs for a random walk; covariances do not depend on Xs
    assert_allclose(x, X_WALK * 10, rtol=1e-9)
    assert_allclose(P, P_WALK, rtol=1e-9)


def test_residual_x_used_for_angles():
    def wrap(a, b):
        return (a - b + np.pi) % (2 * np.pi) - np.pi

    ckf = make(identity, q=0.01, residual_x=wrap)
    Xs = np.array([[3.0], [-3.1]])
    Ps = np.array([[[0.01]], [[0.01]]])
    x, _, _ = ckf.rts_smoother(Xs, Ps)
    # Pp = 0.02, K = 1/2, wrapped difference = -6.1 + 2 pi
    # x = 3 + (2 pi - 6.1)/2 = pi - 0.05
    assert_allclose(x[0], [np.pi - 0.05], rtol=1e-9)


# LOOKS WRONG: the residual example sets "y = 2*np.pi" when y < -np.pi; expected "y += 2*np.pi", since assignment discards the difference.
# LOOKS WRONG: the class is described as "Cubuture Kalman filter (UKF)"; expected "Cubature Kalman filter (CKF)", since the UKF is a different filter.
# NOT SETTLED: per-step indexing of Qs and dts; does element k or element k+1 govern the transition from step k to k+1?
# NOT SETTLED: the gain returned for the final step, which has no successor; should K[n-1] be zero or something else?
