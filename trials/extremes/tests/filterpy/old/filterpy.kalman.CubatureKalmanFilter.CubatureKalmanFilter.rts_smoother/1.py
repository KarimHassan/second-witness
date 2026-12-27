import numpy as np
import pytest

from filterpy.kalman.CubatureKalmanFilter import CubatureKalmanFilter


def make_filter(dim_x, fx, dt=1.0, Q=None, **kwargs):
    ckf = CubatureKalmanFilter(dim_x=dim_x, dim_z=1, dt=dt,
                               hx=lambda x: x[:1], fx=fx, **kwargs)
    ckf.Q = np.eye(dim_x) if Q is None else Q
    return ckf


def identity(x, dt):
    return x


F_CV = np.array([[1.0, 1.0], [0.0, 1.0]])


def constant_velocity(x, dt):
    return np.dot(F_CV, x)


def two_step_1d():
    Xs = np.array([[1.0], [4.0]])
    Ps = np.array([[[2.0]], [[2.0]]])
    return Xs, Ps


def test_two_step_scalar_random_walk():
    ckf = make_filter(1, identity)
    Xs, Ps = two_step_1d()
    x, P, K = ckf.rts_smoother(Xs, Ps)

    # P_pred = 2 + 1 = 3; G = 2/3
    np.testing.assert_allclose(K[0], [[2.0 / 3.0]])
    # x0 = 1 + 2/3 * (4 - 1) = 3; last step stays 4
    np.testing.assert_allclose(x, [[3.0], [4.0]])
    # P0 = 2 + (2/3)^2 * (2 - 3) = 14/9; last step stays 2
    np.testing.assert_allclose(P, [[[14.0 / 9.0]], [[2.0]]])


def test_three_step_recursion_uses_smoothed_successor():
    ckf = make_filter(1, identity)
    Xs = np.array([[0.0], [1.0], [5.0]])
    Ps = np.ones((3, 1, 1))
    x, P, K = ckf.rts_smoother(Xs, Ps)

    # k=1: P_pred=2, G=.5, x=1+.5*(5-1)=3, P=1+.25*(1-2)=.75
    # k=0: P_pred=2, G=.5, x=0+.5*(3-0)=1.5, P=1+.25*(.75-2)=.6875
    np.testing.assert_allclose(x, [[1.5], [3.0], [5.0]])
    np.testing.assert_allclose(P[:, 0, 0], [0.6875, 0.75, 1.0])
    np.testing.assert_allclose(K[0], [[0.5]])
    np.testing.assert_allclose(K[1], [[0.5]])


def test_two_dimensional_constant_velocity():
    ckf = make_filter(2, constant_velocity)
    Xs = np.array([[0.0, 1.0], [2.0, 2.0]])
    Ps = np.array([np.eye(2), np.eye(2)])
    x, P, K = ckf.rts_smoother(Xs, Ps)

    # x_pred = [1, 1]; P_pred = F F' + I = [[3,1],[1,2]]
    # G = F' inv(P_pred) = [[1,0],[1,1]] [[2,-1],[-1,3]]/5 = [[.4,-.2],[.2,.4]]
    np.testing.assert_allclose(K[0], [[0.4, -0.2], [0.2, 0.4]], atol=1e-12)
    # x0 = [0,1] + G [1,1] = [0.2, 1.6]
    np.testing.assert_allclose(x[0], [0.2, 1.6])
    # P0 = I + G (I - P_pred) G' = [[.8,-.2],[-.2,.6]]
    np.testing.assert_allclose(P[0], [[0.8, -0.2], [-0.2, 0.6]], atol=1e-12)
    np.testing.assert_allclose(x[1], [2.0, 2.0])
    np.testing.assert_allclose(P[1], np.eye(2), atol=1e-12)


def test_column_vector_means_keep_their_shape():
    ckf = make_filter(2, constant_velocity)
    Xs = np.array([[[0.0], [1.0]], [[2.0], [2.0]]])
    Ps = np.array([np.eye(2), np.eye(2)])
    x, P, _ = ckf.rts_smoother(Xs, Ps)

    assert x.shape == (2, 2, 1)
    assert P.shape == (2, 2, 2)
    # same arithmetic as the 2-D constant velocity case
    np.testing.assert_allclose(x, [[[0.2], [1.6]], [[2.0], [2.0]]])
    np.testing.assert_allclose(P[0], [[0.8, -0.2], [-0.2, 0.6]], atol=1e-12)


def test_flat_means_keep_their_shape():
    ckf = make_filter(2, constant_velocity)
    Xs = np.array([[0.0, 1.0], [2.0, 2.0], [3.0, 1.0]])
    Ps = np.array([np.eye(2)] * 3)
    x, P, _ = ckf.rts_smoother(Xs, Ps)

    assert x.shape == (3, 2)
    assert P.shape == (3, 2, 2)


def test_supplied_Qs_replace_self_Q():
    ckf = make_filter(1, identity, Q=np.array([[100.0]]))
    Xs, Ps = two_step_1d()
    Qs = [np.array([[2.0]]), np.array([[2.0]])]
    x, P, K = ckf.rts_smoother(Xs, Ps, Qs=Qs)

    # P_pred = 2 + 2 = 4; G = .5
    np.testing.assert_allclose(K[0], [[0.5]])
    # x0 = 1 + .5*3 = 2.5
    np.testing.assert_allclose(x[0], [2.5])
    # P0 = 2 + .25*(2 - 4) = 1.5
    np.testing.assert_allclose(P[0], [[1.5]])


def drift(x, dt):
    return x + dt


def test_omitted_dts_uses_constructor_dt():
    ckf = make_filter(1, drift, dt=0.5)
    Xs, Ps = two_step_1d()
    x, _, _ = ckf.rts_smoother(Xs, Ps)

    # x_pred = 1.5; x0 = 1 + 2/3*(4 - 1.5) = 8/3
    np.testing.assert_allclose(x[0], [8.0 / 3.0])


@pytest.mark.parametrize("dts", [2.0, [2.0, 2.0], np.array([2.0, 2.0])])
def test_supplied_dts_are_used(dts):
    ckf = make_filter(1, drift, dt=0.5)
    Xs, Ps = two_step_1d()
    x, _, _ = ckf.rts_smoother(Xs, Ps, dts=dts)

    # x_pred = 3; x0 = 1 + 2/3*(4 - 3) = 5/3
    np.testing.assert_allclose(x[0], [5.0 / 3.0])


def test_fx_args_are_passed_after_state_and_dt():
    def fx(x, dt, u, scale):
        return x + u * scale

    ckf = make_filter(1, fx)
    Xs, Ps = two_step_1d()
    x, P, _ = ckf.rts_smoother(Xs, Ps, fx_args=(1.5, 2.0))

    # x_pred = 1 + 1.5*2 = 4; x0 = 1 + 2/3*(4 - 4) = 1
    np.testing.assert_allclose(x[0], [1.0])
    # P0 = 2 + (2/3)^2 * (2 - 3) = 14/9
    np.testing.assert_allclose(P[0], [[14.0 / 9.0]])


def test_nonlinear_fx_follows_cubature_rule():
    def square(x, dt):
        return x**2

    ckf = make_filter(1, square)
    Xs = np.array([[1.0], [22.0]])
    Ps = np.array([[[4.0]], [[4.0]]])
    x, P, K = ckf.rts_smoother(Xs, Ps)

    # cubature points 1 +/- 2 = 3, -1; propagated 9, 1; mean 5
    # P_pred = (16 + 16)/2 + 1 = 17
    # cross cov = (2*4 + (-2)*(-4))/2 = 8; G = 8/17
    np.testing.assert_allclose(K[0], [[8.0 / 17.0]])
    # x0 = 1 + 8/17*(22 - 5) = 9
    np.testing.assert_allclose(x[0], [9.0])
    # P0 = 4 + (8/17)^2 * (4 - 17) = 4 - 832/289
    np.testing.assert_allclose(P[0], [[4.0 - 832.0 / 289.0]])


def test_residual_x_is_used_for_angle_states():
    def wrap_residual(a, b):
        return (a - b + np.pi) % (2 * np.pi) - np.pi

    ckf = make_filter(1, identity, residual_x=wrap_residual)
    Xs = np.array([[3.1], [-3.1]])
    Ps = np.array([[[2.0]], [[2.0]]])
    x, P, _ = ckf.rts_smoother(Xs, Ps)

    # residual = -6.2 + 2*pi; G = 2/3; x0 = 3.1 + 2/3*(2*pi - 6.2)
    expected = 3.1 + 2.0 / 3.0 * (2 * np.pi - 6.2)
    np.testing.assert_allclose(wrap_residual(x[0], expected), [0.0], atol=1e-10)
    # P0 = 2 + (2/3)^2 * (2 - 3) = 14/9
    np.testing.assert_allclose(P[0], [[14.0 / 9.0]])


# LOOKS WRONG: the residual example does `y = 2*np.pi` when y < -np.pi; expected `y += 2*np.pi`, because assignment discards the difference.
# LOOKS WRONG: the class is described as "Cubuture Kalman filter (UKF)"; expected "Cubature Kalman filter (CKF)", since UKF is the unscented filter.
# LOOKS WRONG: the residual example returns only the scalar difference of element 0; expected a full residual vector, since x and y are stated to be state vectors.

# NOT SETTLED: whether the step from k to k+1 uses Qs[k] and dts[k] or Qs[k+1] and dts[k+1]; which index should apply when they vary over time?
