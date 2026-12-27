import numpy as np
import pytest
from filterpy.kalman.CubatureKalmanFilter import CubatureKalmanFilter


def hx(x):
    return x[:1]


def fx_identity(x, dt):
    return x


def fx_cv(x, dt):
    F = np.array([[1.0, dt], [0.0, 1.0]])
    return np.dot(F, x)


def make_1d(fx=fx_identity, q=1.0):
    f = CubatureKalmanFilter(dim_x=1, dim_z=1, dt=1.0, hx=hx, fx=fx)
    f.Q = np.array([[q]])
    return f


def make_2d(scale=1.0):
    f = CubatureKalmanFilter(dim_x=2, dim_z=1, dt=1.0, hx=hx, fx=fx_cv)
    f.Q = np.eye(2) * scale**2
    return f


def data_1d():
    Xs = np.array([[1.0], [3.0]])
    Ps = np.array([[[4.0]], [[2.0]]])
    return Xs, Ps


def data_2d(scale=1.0):
    Xs = np.array([[0.0, 1.0], [2.0, 2.0]]) * scale
    Ps = np.array([np.eye(2), np.eye(2)]) * scale**2
    return Xs, Ps


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_two_step_scalar():
    Xs, Ps = data_1d()
    x, P, K = make_1d().rts_smoother(Xs, Ps)
    # P_pred = 4 + 1 = 5; K = 4/5 = 0.8
    close(K[0], [[0.8]])
    # x0 = 1 + 0.8*(3 - 1) = 2.6; last step stays 3
    close(x, [[2.6], [3.0]])
    # P0 = 4 + 0.8^2*(2 - 5) = 2.08; last step stays 2
    close(P, [[[2.08]], [[2.0]]])


def test_three_step_backward_recursion():
    Xs = np.array([[1.0], [2.0], [4.0]])
    Ps = np.ones((3, 1, 1))
    x, P, K = make_1d().rts_smoother(Xs, Ps)
    # each step: P_pred = 1 + 1 = 2; K = 1/2
    close(K[:2], [[[0.5]], [[0.5]]])
    # x1 = 2 + 0.5*(4 - 2) = 3; x0 = 1 + 0.5*(3 - 1) = 2
    close(x, [[2.0], [3.0], [4.0]])
    # P1 = 1 + 0.25*(1 - 2) = 0.75; P0 = 1 + 0.25*(0.75 - 2) = 0.6875
    close(P, [[[0.6875]], [[0.75]], [[1.0]]])


def test_two_dimensional_constant_velocity_default_dt():
    Xs, Ps = data_2d()
    x, P, K = make_2d().rts_smoother(Xs, Ps)
    # F = [[1,1],[0,1]]; P_pred = F F' + I = [[3,1],[1,2]]
    # K = F' inv(P_pred) = [[1,0],[1,1]] [[.4,-.2],[-.2,.6]] = [[.4,-.2],[.2,.4]]
    close(K[0], [[0.4, -0.2], [0.2, 0.4]])
    # x0 = [0,1] + K([2,2] - [1,1]) = [0.2, 1.6]
    close(x, [[0.2, 1.6], [2.0, 2.0]])
    # P0 = I + K(I - P_pred)K' = I + [[-.2,-.2],[-.2,-.4]]
    close(P[0], [[0.8, -0.2], [-0.2, 0.6]])
    close(P[1], np.eye(2))


@pytest.mark.parametrize("dts", [2.0, [2.0, 2.0]])
def test_dts_overrides_constructor_dt(dts):
    Xs, Ps = data_2d()
    x, P, K = make_2d().rts_smoother(Xs, Ps, dts=dts)
    # F = [[1,2],[0,1]]; P_pred = F F' + I = [[6,2],[2,2]]
    # K = [[1,0],[2,1]] [[.25,-.25],[-.25,.75]] = [[.25,-.25],[.25,.25]]
    close(K[0], [[0.25, -0.25], [0.25, 0.25]])
    # x0 = [0,1] + K([2,2] - [2,1]) = [-0.25, 1.25]
    close(x[0], [-0.25, 1.25])
    # P0 = I + K(I - P_pred)K' = I + [[-.125,-.25],[-.25,-.625]]
    close(P[0], [[0.875, -0.25], [-0.25, 0.375]])


def test_column_vector_states_keep_shape():
    Xs, Ps = data_1d()
    x, P, _ = make_1d().rts_smoother(Xs.reshape(2, 1, 1), Ps)
    assert x.shape == (2, 1, 1)
    # x0 = 1 + 0.8*(3 - 1) = 2.6
    close(x, [[[2.6]], [[3.0]]])
    # P0 = 4 + 0.64*(2 - 5) = 2.08
    close(P, [[[2.08]], [[2.0]]])


def test_explicit_Qs_used_instead_of_self_Q():
    Xs, Ps = data_1d()
    Qs = [np.array([[1.0]]), np.array([[1.0]])]
    x, P, K = make_1d(q=100.0).rts_smoother(Xs, Ps, Qs=Qs)
    # P_pred = 4 + 1 = 5; K = 0.8
    close(K[0], [[0.8]])
    # x0 = 1 + 0.8*2 = 2.6
    close(x[0], [2.6])
    # P0 = 4 - 0.64*3 = 2.08
    close(P[0], [[2.08]])


def test_fx_args_are_passed_to_fx():
    def fx_gain(x, dt, gain):
        return gain * x

    Xs = np.array([[1.0], [3.0]])
    Ps = np.ones((2, 1, 1))
    x, P, K = make_1d(fx=fx_gain).rts_smoother(Xs, Ps, fx_args=(2.0,))
    # P_pred = 2^2*1 + 1 = 5; K = 1*2/5 = 0.4
    close(K[0], [[0.4]])
    # x0 = 1 + 0.4*(3 - 2*1) = 1.4
    close(x[0], [1.4])
    # P0 = 1 + 0.16*(1 - 5) = 0.36
    close(P[0], [[0.36]])


def test_nonlinear_fx_uses_cubature_points():
    def fx_square(x, dt):
        return x**2

    Xs = np.array([[2.0], [6.0]])
    Ps = np.ones((2, 1, 1))
    x, P, K = make_1d(fx=fx_square).rts_smoother(Xs, Ps)
    # points 1, 3 -> 1, 9; mean 5; P_pred = (16 + 16)/2 + 1 = 17
    # cross cov = ((-1)(-4) + (1)(4))/2 = 4; K = 4/17
    close(K[0], [[4.0 / 17.0]])
    # x0 = 2 + 4/17*(6 - 5) = 38/17
    close(x[0], [38.0 / 17.0])
    # P0 = 1 + (4/17)^2*(1 - 17) = 33/289
    close(P[0], [[33.0 / 289.0]])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_change_of_units(s):
    Xs, Ps = data_2d(s)
    x, P, K = make_2d(s).rts_smoother(Xs, Ps)
    # same as the unit-scale case: K unchanged (dimensionless ratio of covariances)
    close(K[0], [[0.4, -0.2], [0.2, 0.4]])
    # x0 = s*[0.2, 1.6]; x1 = s*[2, 2]
    close(x, np.array([[0.2, 1.6], [2.0, 2.0]]) * s)
    # P0 = s^2*[[.8,-.2],[-.2,.6]]
    close(P[0], np.array([[0.8, -0.2], [-0.2, 0.6]]) * s**2)
    close(P[1], np.eye(2) * s**2)


def test_second_call_after_changing_Q():
    Xs, Ps = data_1d()
    f = make_1d()
    f.rts_smoother(Xs, Ps)
    f.Q = np.array([[3.0]])
    x, P, K = f.rts_smoother(Xs, Ps)
    # P_pred = 4 + 3 = 7; K = 4/7
    close(K[0], [[4.0 / 7.0]])
    # x0 = 1 + 4/7*2 = 15/7
    close(x[0], [15.0 / 7.0])
    # P0 = 4 + 16/49*(2 - 7) = 116/49
    close(P[0], [[116.0 / 49.0]])


def test_second_call_with_different_dts():
    Xs, Ps = data_2d()
    f = make_2d()
    f.rts_smoother(Xs, Ps, dts=2.0)
    x, P, _ = f.rts_smoother(Xs, Ps, dts=1.0)
    # dt = 1: x0 = [0.2, 1.6]; P0 = [[.8,-.2],[-.2,.6]]
    close(x[0], [0.2, 1.6])
    close(P[0], [[0.8, -0.2], [-0.2, 0.6]])


def test_angle_state_uses_mean_and_residual_functions():
    def wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def residual(a, b):
        return wrap(a - b)

    def mean(sigmas, Wm):
        return np.array([np.arctan2(np.dot(Wm, np.sin(sigmas[:, 0])),
                                    np.dot(Wm, np.cos(sigmas[:, 0])))])

    f = CubatureKalmanFilter(dim_x=1, dim_z=1, dt=1.0, hx=hx, fx=fx_identity,
                             x_mean_fn=mean, residual_x=residual)
    f.Q = np.array([[1.0]])
    Xs = np.array([[np.pi - 0.1], [-np.pi + 0.1]])
    Ps = np.ones((2, 1, 1))
    x, P, _ = f.rts_smoother(Xs, Ps)
    # P_pred = 2; K = 0.5; residual = +0.2; x0 = pi - 0.1 + 0.5*0.2 = pi
    # pi and -pi are the same angle, so compare the wrapped difference
    assert abs(wrap(x[0, 0] - np.pi)) < 1e-6
    # P0 = 1 + 0.25*(1 - 2) = 0.75
    close(P[0], [[0.75]])


# LOOKS WRONG: the residual_x/residual_z example sets `y = 2*np.pi` when y < -np.pi, expected `y += 2*np.pi`, because the stated version discards the difference.
# LOOKS WRONG: the class is described as "Cubuture Kalman filter (UKF)", expected "Cubature Kalman filter (CKF)", because the UKF is a different filter.
# LOOKS WRONG: x_prior is documented as numpy.array(dim_x, 1) while x is numpy.array(dim_x), expected one shape, because x_prior is a copy of the predicted x.
# NOT SETTLED: indexing of Qs and dts; does the transition from step k to k+1 use element k or element k+1?
