import numpy as np
import pytest

from filterpy.kalman.CubatureKalmanFilter import CubatureKalmanFilter


def linear_fx(x, dt):
    F = np.array([[1.0, dt], [0.0, 1.0]])
    return F @ x


def identity_fx(x, dt):
    return x


def make_filter(dim_x, fx, Q, dt=1.0, **kwargs):
    kf = CubatureKalmanFilter(dim_x=dim_x, dim_z=1, dt=dt,
                              hx=lambda x: x[:1], fx=fx, **kwargs)
    kf.Q = np.array(Q, dtype=float)
    return kf


def scalar_walk_data():
    Xs = np.array([[1.0], [2.0], [4.0]])
    Ps = np.array([[[2.0]], [[2.0]], [[2.0]]])
    return Xs, Ps


def test_scalar_random_walk_means():
    kf = make_filter(1, identity_fx, [[1.0]])
    x, P, K = kf.rts_smoother(*scalar_walk_data())
    expected = [
        [23 / 9],  # Pp=2+1=3, K=2/3; 1 + 2/3*(10/3 - 1) = 23/9
        [10 / 3],  # 2 + 2/3*(4 - 2) = 10/3
        [4.0],     # final filtered state is already smoothed
    ]
    np.testing.assert_allclose(x, expected, rtol=1e-9)


def test_scalar_random_walk_covariances():
    kf = make_filter(1, identity_fx, [[1.0]])
    x, P, K = kf.rts_smoother(*scalar_walk_data())
    expected = [
        [[110 / 81]],  # 2 + (2/3)^2*(14/9 - 3) = 2 - 52/81
        [[14 / 9]],    # 2 + (2/3)^2*(2 - 3) = 2 - 4/9
        [[2.0]],       # final filtered covariance
    ]
    np.testing.assert_allclose(P, expected, rtol=1e-9)


def test_scalar_random_walk_gains():
    kf = make_filter(1, identity_fx, [[1.0]])
    x, P, K = kf.rts_smoother(*scalar_walk_data())
    # each step: cross covariance 2 / predicted covariance (2+1) = 2/3
    np.testing.assert_allclose(K[:2], [[[2 / 3]], [[2 / 3]]], rtol=1e-9)


def two_state_data():
    Xs = np.array([[0.0, 1.0], [2.0, 1.5]])
    Ps = np.array([np.eye(2), np.eye(2)])
    return Xs, Ps


def test_constant_velocity_one_step():
    kf = make_filter(2, linear_fx, np.eye(2))
    x, P, K = kf.rts_smoother(*two_state_data())
    # xp = F x0 = [1, 1]; Pp = F F' + I = [[3,1],[1,2]]
    # K = F' Pp^-1 = [[1,0],[1,1]] [[2,-1],[-1,3]]/5
    np.testing.assert_allclose(K[0], [[0.4, -0.2], [0.2, 0.4]], atol=1e-9)
    # x0 + K([2,1.5]-[1,1]) = [0,1] + [0.3, 0.4]
    np.testing.assert_allclose(x[0], [0.3, 1.4], atol=1e-9)
    # I + K (I - Pp) K' = I + [[-0.2,-0.2],[-0.2,-0.4]]
    np.testing.assert_allclose(P[0], [[0.8, -0.2], [-0.2, 0.6]], atol=1e-9)
    np.testing.assert_allclose(x[1], [2.0, 1.5], atol=1e-12)
    np.testing.assert_allclose(P[1], np.eye(2), atol=1e-12)


def test_column_vector_means_keep_their_shape():
    kf = make_filter(2, lambda x, dt: np.array([x[0] + dt * x[1], x[1]]),
                     np.eye(2))
    Xs, Ps = two_state_data()
    x, P, K = kf.rts_smoother(Xs.reshape(2, 2, 1), Ps)
    assert x.shape == (2, 2, 1)
    assert P.shape == (2, 2, 2)
    # same arithmetic as the one-step constant velocity case
    np.testing.assert_allclose(x[0], [[0.3], [1.4]], atol=1e-9)
    np.testing.assert_allclose(P[0], [[0.8, -0.2], [-0.2, 0.6]], atol=1e-9)


def test_flat_means_keep_their_shape():
    kf = make_filter(2, linear_fx, np.eye(2))
    x, P, K = kf.rts_smoother(*two_state_data())
    assert x.shape == (2, 2)
    assert P.shape == (2, 2, 2)
    assert K[0].shape == (2, 2)


@pytest.mark.parametrize("dts", [2.0, [2.0, 2.0]])
def test_supplied_dts_overrides_filter_dt(dts):
    kf = make_filter(2, linear_fx, np.eye(2), dt=1.0)
    Xs = np.array([[0.0, 1.0], [4.0, 2.0]])
    Ps = np.array([np.eye(2), np.eye(2)])
    x, P, K = kf.rts_smoother(Xs, Ps, dts=dts)
    # Pp = [[6,2],[2,2]]; K = [[1,0],[2,1]] [[2,-2],[-2,6]]/8
    np.testing.assert_allclose(K[0], [[0.25, -0.25], [0.25, 0.25]], atol=1e-9)
    # [0,1] + K([4,2]-[2,1]) = [0,1] + [0.25, 0.75]
    np.testing.assert_allclose(x[0], [0.25, 1.75], atol=1e-9)


def test_omitted_dts_uses_filter_dt():
    kf = make_filter(2, linear_fx, np.eye(2), dt=2.0)
    Xs = np.array([[0.0, 1.0], [4.0, 2.0]])
    Ps = np.array([np.eye(2), np.eye(2)])
    x, P, K = kf.rts_smoother(Xs, Ps)
    # dt=2 arithmetic: [0,1] + [0.25, 0.75]
    np.testing.assert_allclose(x[0], [0.25, 1.75], atol=1e-9)


def test_supplied_Qs_override_filter_Q():
    kf = make_filter(1, identity_fx, [[100.0]])
    Qs = [np.array([[1.0]])] * 3
    x, P, K = kf.rts_smoother(*scalar_walk_data(), Qs=Qs)
    # same as Q=1: 23/9 and 110/81
    np.testing.assert_allclose(x[0], [23 / 9], rtol=1e-9)
    np.testing.assert_allclose(P[0], [[110 / 81]], rtol=1e-9)


def test_fx_args_follow_state_and_dt():
    def fx(x, dt, u):
        return x + u * dt

    kf = make_filter(1, fx, [[1.0]], dt=0.5)
    x, P, K = kf.rts_smoother(np.array([[1.0], [5.0]]),
                              np.array([[[1.0]], [[1.0]]]),
                              fx_args=(3.0,))
    # xp = 1 + 3*0.5 = 2.5; K = 1/2; 1 + 0.5*(5 - 2.5) = 2.25
    np.testing.assert_allclose(x[0], [2.25], rtol=1e-9)
    # 1 + 0.25*(1 - 2) = 0.75
    np.testing.assert_allclose(P[0], [[0.75]], rtol=1e-9)


def test_nonlinear_transition_uses_cubature_points():
    kf = make_filter(1, lambda x, dt: x ** 2, [[4.0]])
    x, P, K = kf.rts_smoother(np.array([[1.0], [10.0]]),
                              np.array([[[4.0]], [[10.0]]]))
    # points 1 +/- 2 = {3,-1} -> {9,1}; xp = 5; Pp = 16 + 4 = 20
    # cross = (2*4 + (-2)*(-4))/2 = 8; K = 8/20
    np.testing.assert_allclose(K[0], [[0.4]], rtol=1e-9)
    # 1 + 0.4*(10 - 5) = 3
    np.testing.assert_allclose(x[0], [3.0], rtol=1e-9)
    # 4 + 0.16*(10 - 20) = 2.4
    np.testing.assert_allclose(P[0], [[2.4]], rtol=1e-9)


def test_angle_state_uses_custom_mean_and_residual():
    def wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def mean(sigmas, Wm):
        s = np.asarray(sigmas)
        return np.array([np.arctan2(np.dot(Wm, np.sin(s[:, 0])),
                                    np.dot(Wm, np.cos(s[:, 0])))])

    def residual(a, b):
        return wrap(np.asarray(a) - np.asarray(b))

    kf = make_filter(1, identity_fx, [[0.01]],
                     x_mean_fn=mean, residual_x=residual)
    x, P, K = kf.rts_smoother(np.array([[3.1], [-3.1]]),
                              np.array([[[0.01]], [[0.01]]]))
    # K = 0.01/0.02 = 0.5; wrap(-3.1 - 3.1) = 2*pi - 6.2
    # 3.1 + 0.5*(2*pi - 6.2) = pi
    np.testing.assert_allclose(wrap(x[0, 0] - np.pi), 0.0, atol=1e-9)
    # 0.01 + 0.25*(0.01 - 0.02) = 0.0075
    np.testing.assert_allclose(P[0], [[0.0075]], rtol=1e-9)


# LOOKS WRONG: the residual_z/residual_x example sets `y = 2*np.pi` when y < -pi, I would expect `y += 2*np.pi`, because assignment discards the difference instead of wrapping it.
# LOOKS WRONG: the class is described as "Cubature Kalman filter (UKF)", I would expect "(CKF)", because UKF names the unscented filter, a different method.
# LOOKS WRONG: x_prior is documented as shape (dim_x, 1) while x is shape (dim_x), I would expect the same shape for both, because the prior is a copy of the state estimate.

# NOT SETTLED: per-step indexing of Qs and dts, does the transition from step k to k+1 use entry k or entry k+1?
# NOT SETTLED: the smoother gain for the final step, which has no successor, should K[-1] be zero, omitted, or something else?
