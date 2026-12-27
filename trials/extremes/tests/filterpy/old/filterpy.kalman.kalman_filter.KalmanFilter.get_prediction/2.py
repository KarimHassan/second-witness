import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter():
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.array([[2.0], [3.0]])
    kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    kf.P = np.array([[4.0, 1.0], [1.0, 2.0]])
    kf.Q = np.array([[0.5, 0.1], [0.1, 0.2]])
    return kf


def check(result, expected_x, expected_P):
    x, P = result
    expected_x = np.array(expected_x)
    expected_P = np.array(expected_P)
    assert x.shape == expected_x.shape
    assert P.shape == expected_P.shape
    np.testing.assert_allclose(x, expected_x)
    np.testing.assert_allclose(P, expected_P)


# x = F x = [1*2 + 1*3, 0*2 + 1*3] = [5, 3]
X_PRED = [[5.0], [3.0]]
# F P = [[5, 3], [1, 2]]; F P F' = [[8, 3], [3, 2]]
# F P F' + Q = [[8+0.5, 3+0.1], [3+0.1, 2+0.2]]
P_PRED = [[8.5, 3.1], [3.1, 2.2]]


def test_uses_stored_F_and_Q_without_control():
    check(make_filter().get_prediction(), X_PRED, P_PRED)


def test_one_dimensional_state_keeps_shape():
    kf = make_filter()
    kf.x = np.array([2.0, 3.0])
    # same arithmetic as X_PRED, as a 1-D vector
    check(kf.get_prediction(), [5.0, 3.0], P_PRED)


def test_control_uses_stored_B_when_B_is_none():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    # F x + B u = [5 + 0.5*4, 3 + 1*4] = [7, 7]; u does not change P
    check(kf.get_prediction(u=np.array([[4.0]])), [[7.0], [7.0]], P_PRED)


def test_B_argument_overrides_stored_B():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    B = np.array([[1.0], [0.0]])
    # F x + B u = [5 + 1*4, 3 + 0*4] = [9, 3]
    check(kf.get_prediction(u=np.array([[4.0]]), B=B), [[9.0], [3.0]], P_PRED)


def test_zero_control_adds_nothing():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    # F x + B*0 = [5, 3]
    check(kf.get_prediction(u=np.array([[0.0]])), X_PRED, P_PRED)


def test_F_argument_overrides_stored_F():
    F = np.array([[1.0, 2.0], [0.0, 1.0]])
    # x = [2 + 2*3, 3] = [8, 3]
    # F P = [[6, 5], [1, 2]]; F P F' = [[16, 5], [5, 2]]
    # + Q = [[16.5, 5.1], [5.1, 2.2]]
    check(make_filter().get_prediction(F=F),
          [[8.0], [3.0]], [[16.5, 5.1], [5.1, 2.2]])


def test_Q_argument_overrides_stored_Q():
    Q = np.array([[1.0, 0.0], [0.0, 2.0]])
    # F P F' + Q = [[8+1, 3+0], [3+0, 2+2]] = [[9, 3], [3, 4]]
    check(make_filter().get_prediction(Q=Q),
          X_PRED, [[9.0, 3.0], [3.0, 4.0]])


def test_scalar_Q_for_one_dimensional_problem():
    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([[3.0]])
    kf.F = np.array([[2.0]])
    kf.P = np.array([[4.0]])
    # x = 2*3 = 6; P = 2*4*2 + 5 = 21
    check(kf.get_prediction(Q=5.0), [[6.0]], [[21.0]])


@pytest.mark.parametrize("use_overrides", [False, True])
def test_does_not_modify_object_or_arguments(use_overrides):
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    names = ("x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post")
    before = {name: np.copy(getattr(kf, name)) for name in names}

    kwargs = {}
    if use_overrides:
        kwargs = {
            "u": np.array([[4.0]]),
            "B": np.array([[1.0], [0.0]]),
            "F": np.array([[1.0, 2.0], [0.0, 1.0]]),
            "Q": np.eye(2),
        }
    originals = {key: value.copy() for key, value in kwargs.items()}

    kf.get_prediction(**kwargs)

    for name in names:
        np.testing.assert_array_equal(getattr(kf, name), before[name])
    for key, value in kwargs.items():
        np.testing.assert_array_equal(value, originals[key])


def test_repeated_calls_give_same_result():
    kf = make_filter()
    check(kf.get_prediction(), X_PRED, P_PRED)
    check(kf.get_prediction(), X_PRED, P_PRED)


# LOOKS WRONG: the class docs say `f.R = 5` may be a scalar, then "this must be a 2 dimensional array"; I would expect one rule, because the two statements conflict.
# LOOKS WRONG: the class docs list a `compute_log_likelihood` parameter (default True), but the outlined `__init__(self, dim_x, dim_z)` does not accept it; I would expect the docs and signature to match.
# NOT SETTLED: the formula for how `alpha` enters the predicted covariance is not given; should get_prediction return alpha^2 F P F' + Q, or something else?
# NOT SETTLED: for dim_x > 1, a scalar Q could mean Q times the identity or Q added to every element; which is intended?
