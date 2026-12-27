import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter(x, P, H, R):
    H = np.array(H, dtype=float)
    f = KalmanFilter(dim_x=H.shape[1], dim_z=H.shape[0])
    f.x = np.array(x, dtype=float)
    f.P = np.array(P, dtype=float)
    f.H = H
    f.R = np.array(R, dtype=float)
    return f


def check(result, x_expected, P_expected):
    x, P = result
    n = len(x_expected)
    assert np.size(x) == n
    assert np.shape(P) == (n, n)
    np.testing.assert_allclose(np.ravel(x), x_expected, atol=1e-12)
    np.testing.assert_allclose(P, P_expected, atol=1e-12)


def position_velocity(x=((2.0,), (1.0,))):
    return make_filter(x, [[4, 2], [2, 3]], [[1, 0]], [[1]])


# S = 4+1 = 5; K = [4, 2]/5 = [0.8, 0.4]; y = 12-2 = 10
# x = [2+0.8*10, 1+0.4*10] = [10, 5]
PV_X = [10.0, 5.0]
# (I-KH)P = [[0.2, 0], [-0.4, 1]] [[4, 2], [2, 3]] = [[0.8, 0.4], [0.4, 2.2]]
PV_P = [[0.8, 0.4], [0.4, 2.2]]


def test_scalar_filter():
    f = make_filter([[2]], [[4]], [[1]], [[1]])
    # S = 4+1 = 5; K = 4/5 = 0.8; x = 2+0.8*(7-2) = 6; P = (1-0.8)*4 = 0.8
    check(f.get_update(7.0), [6.0], [[0.8]])


@pytest.mark.parametrize("z", [12.0, [12.0], np.array([12.0]), np.array([[12.0]])])
def test_position_velocity_accepts_forms_of_scalar_measurement(z):
    check(position_velocity().get_update(z), PV_X, PV_P)


def test_column_state_keeps_column_shape():
    x, _ = position_velocity().get_update(12.0)
    assert x.shape == (2, 1)


def test_one_dimensional_state():
    f = position_velocity(x=(2.0, 1.0))
    check(f.get_update(12.0), PV_X, PV_P)


def test_scalar_R():
    f = position_velocity()
    f.R = 1.0  # same value as [[1]]
    check(f.get_update(12.0), PV_X, PV_P)


@pytest.mark.parametrize("z", [
    [6.0, 10.0],
    np.array([6.0, 10.0]),
    np.array([[6.0], [10.0]]),
    np.array([[6.0, 10.0]]),
])
def test_two_measurements_independent(z):
    f = make_filter([[1], [2]], [[4, 0], [0, 9]], np.eye(2), [[1, 0], [0, 3]])
    # K = diag(4/(4+1), 9/(9+3)) = diag(0.8, 0.75)
    # x = [1+0.8*5, 2+0.75*8] = [5, 8]; P = diag(0.2*4, 0.25*9) = diag(0.8, 2.25)
    check(f.get_update(z), [5.0, 8.0], [[0.8, 0], [0, 2.25]])


def test_one_dimensional_state_with_column_measurement():
    f = make_filter([1, 2], [[4, 0], [0, 9]], np.eye(2), [[1, 0], [0, 3]])
    # same arithmetic as the independent case: x = [5, 8], P = diag(0.8, 2.25)
    check(f.get_update(np.array([[6.0], [10.0]])), [5.0, 8.0],
          [[0.8, 0], [0, 2.25]])


def test_correlated_covariance():
    f = make_filter([[0], [0]], [[2, 1], [1, 2]], np.eye(2), np.eye(2))
    # S = [[3, 1], [1, 3]]; inv(S) = [[3, -1], [-1, 3]]/8
    # K = P inv(S) = [[5, 1], [1, 5]]/8
    # x = K [8, 16] = [5*8+16, 8+5*16]/8 = [7, 11]
    # P = (I-K)P = [[5, 1], [1, 5]]/8
    check(f.get_update([8.0, 16.0]), [7.0, 11.0],
          [[0.625, 0.125], [0.125, 0.625]])


def test_measurement_mixes_states():
    f = make_filter([[1], [2]], np.eye(2), [[1, 1]], [[2]])
    # S = 1+1+2 = 4; K = [1, 1]/4; y = 11-3 = 8; x = [1+2, 2+2] = [3, 4]
    # P = I - K H = [[0.75, -0.25], [-0.25, 0.75]]
    check(f.get_update(11.0), [3.0, 4.0], [[0.75, -0.25], [-0.25, 0.75]])


def test_measurement_equal_to_prediction_leaves_mean():
    # y = 2-2 = 0, so x stays [2, 1]; P still shrinks to PV_P
    check(position_velocity().get_update(2.0), [2.0, 1.0], PV_P)


def test_returns_tuple_of_two():
    result = position_velocity().get_update(12.0)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_does_not_alter_filter_state():
    f = position_velocity()
    f.predict()
    f.update(3.0)
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "z", "R", "H", "F", "Q", "y", "K", "S", "SI"]
    before = {name: np.array(getattr(f, name), dtype=float) for name in names}
    f.get_update(12.0)
    for name in names:
        np.testing.assert_array_equal(
            np.array(getattr(f, name), dtype=float), before[name], err_msg=name)


def test_repeated_calls_give_same_result():
    f = position_velocity()
    f.get_update(12.0)
    check(f.get_update(12.0), PV_X, PV_P)


def test_does_not_modify_measurement():
    z = np.array([[6.0, 10.0]])
    f = make_filter([[1], [2]], np.eye(2), np.eye(2), np.eye(2))
    f.get_update(z)
    np.testing.assert_array_equal(z, [[6.0, 10.0]])


def test_agrees_with_update():
    f = position_velocity()
    x, P = f.get_update(12.0)
    f.update(12.0)
    np.testing.assert_allclose(x, f.x)
    np.testing.assert_allclose(P, f.P)


# LOOKS WRONG: the example sets f.R = 5 and then says "this must be a 2 dimensional array", I would expect one rule, since a scalar contradicts that note.
# LOOKS WRONG: the example uses F = [[1,1],[0,1]] (dt = 1) with Q_discrete_white_noise(dt=0.1), I would expect the same dt in both, since they model the same time step.
# LOOKS WRONG: compute_log_likelihood is documented as a constructor parameter, I would expect it in __init__ or not listed, since the signature is __init__(self, dim_x, dim_z).
# NOT SETTLED: z defaults to None but get_update does not document it, so should None return the current (x, P) unchanged or be rejected?
