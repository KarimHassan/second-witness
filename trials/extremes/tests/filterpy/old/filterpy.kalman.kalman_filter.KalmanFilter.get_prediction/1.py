import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter():
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.array([[2.0], [3.0]])
    kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    kf.P = np.array([[4.0, 1.0], [1.0, 2.0]])
    kf.Q = np.array([[0.5, 0.1], [0.1, 0.25]])
    return kf


def check(result, expected_x, expected_P):
    x, P = result
    expected_x = np.array(expected_x, dtype=float)
    expected_P = np.array(expected_P, dtype=float)
    assert np.shape(x) == expected_x.shape
    assert np.shape(P) == expected_P.shape
    np.testing.assert_allclose(x, expected_x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(P, expected_P, rtol=1e-12, atol=1e-12)


def test_returns_tuple_of_two():
    result = make_filter().get_prediction()
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_prediction_without_control():
    # x = F x = [1*2 + 1*3, 0*2 + 1*3] = [5, 3]
    # F P = [[5, 3], [1, 2]]; F P F' = [[8, 3], [3, 2]]
    # P = F P F' + Q = [[8.5, 3.1], [3.1, 2.25]]
    check(make_filter().get_prediction(),
          [[5.0], [3.0]],
          [[8.5, 3.1], [3.1, 2.25]])


def test_control_with_explicit_B():
    B = np.array([[0.5], [1.0]])
    u = np.array([[4.0]])
    # x = F x + B u = [5, 3] + [0.5*4, 1*4] = [7, 7]
    # control does not change P = [[8.5, 3.1], [3.1, 2.25]]
    check(make_filter().get_prediction(u=u, B=B),
          [[7.0], [7.0]],
          [[8.5, 3.1], [3.1, 2.25]])


def test_B_none_uses_self_B():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    # x = [5, 3] + [0.5*4, 1*4] = [7, 7]
    check(kf.get_prediction(u=np.array([[4.0]])),
          [[7.0], [7.0]],
          [[8.5, 3.1], [3.1, 2.25]])


def test_explicit_B_overrides_self_B():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    B = np.array([[1.0], [-1.0]])
    # x = [5, 3] + [1*4, -1*4] = [9, -1]
    check(kf.get_prediction(u=np.array([[4.0]]), B=B),
          [[9.0], [-1.0]],
          [[8.5, 3.1], [3.1, 2.25]])
    np.testing.assert_array_equal(kf.B, [[0.5], [1.0]])


def test_omitted_u_means_zero_control():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    # u defaults to 0, so x = F x + B*0 = [5, 3]
    check(kf.get_prediction(),
          [[5.0], [3.0]],
          [[8.5, 3.1], [3.1, 2.25]])


def test_explicit_F_overrides_self_F():
    kf = make_filter()
    F = np.array([[1.0, 2.0], [0.0, 1.0]])
    # x = [2 + 2*3, 3] = [8, 3]
    # F P = [[6, 5], [1, 2]]; F P F' = [[16, 5], [5, 2]]
    # P = F P F' + Q = [[16.5, 5.1], [5.1, 2.25]]
    check(kf.get_prediction(F=F),
          [[8.0], [3.0]],
          [[16.5, 5.1], [5.1, 2.25]])
    np.testing.assert_array_equal(kf.F, [[1.0, 1.0], [0.0, 1.0]])


def test_explicit_Q_overrides_self_Q():
    kf = make_filter()
    Q = np.array([[1.0, 0.0], [0.0, 2.0]])
    # P = [[8, 3], [3, 2]] + [[1, 0], [0, 2]] = [[9, 3], [3, 4]]
    check(kf.get_prediction(Q=Q),
          [[5.0], [3.0]],
          [[9.0, 3.0], [3.0, 4.0]])
    np.testing.assert_array_equal(kf.Q, [[0.5, 0.1], [0.1, 0.25]])


def test_one_dimensional_state():
    kf = make_filter()
    kf.x = np.array([2.0, 3.0])
    # x = F x = [2 + 3, 3] = [5, 3], still one dimensional
    check(kf.get_prediction(),
          [5.0, 3.0],
          [[8.5, 3.1], [3.1, 2.25]])


def test_three_states_two_controls():
    kf = KalmanFilter(dim_x=3, dim_z=1)
    kf.x = np.array([[1.0], [2.0], [4.0]])
    kf.F = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    kf.P = np.eye(3)
    kf.Q = np.zeros((3, 3))
    B = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    u = np.array([[3.0], [5.0]])
    # F x = [1 + 2 + 0.5*4, 2 + 4, 4] = [5, 6, 4]
    # B u = [3, 2*5, 3 + 5] = [3, 10, 8]
    # x = [8, 16, 12]
    # P = F I F' = dot products of the rows of F
    #   = [[1+1+0.25, 1+0.5, 0.5], [1.5, 1+1, 1], [0.5, 1, 1]]
    check(kf.get_prediction(u=u, B=B),
          [[8.0], [16.0], [12.0]],
          [[2.25, 1.5, 0.5], [1.5, 2.0, 1.0], [0.5, 1.0, 1.0]])


def test_object_is_not_modified():
    kf = make_filter()
    kf.B = np.array([[0.5], [1.0]])
    names = ["x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: np.array(getattr(kf, name), copy=True) for name in names}
    kf.get_prediction(u=np.array([[4.0]]))
    for name in names:
        np.testing.assert_array_equal(getattr(kf, name), before[name], err_msg=name)


def test_repeated_calls_give_same_result():
    kf = make_filter()
    first_x, first_P = kf.get_prediction()
    second_x, second_P = kf.get_prediction()
    # state is unchanged, so both are x = [5, 3], P = [[8.5, 3.1], [3.1, 2.25]]
    np.testing.assert_allclose(first_x, [[5.0], [3.0]])
    np.testing.assert_allclose(second_x, [[5.0], [3.0]])
    np.testing.assert_allclose(first_P, [[8.5, 3.1], [3.1, 2.25]])
    np.testing.assert_allclose(second_P, [[8.5, 3.1], [3.1, 2.25]])


# LOOKS WRONG: the class Parameters section lists compute_log_likelihood (default True), but I would expect it to be absent or in the constructor, because the signature shown is __init__(self, dim_x, dim_z).
# LOOKS WRONG: get_prediction documents u as "default 0", but the signature says u=None; I would expect the text to say that None means zero control.

# NOT SETTLED: how alpha enters the predicted covariance in get_prediction; should it be alpha**2 * F P F' + Q, some other scaling, or ignored? Values with alpha != 1 are not tested.
# NOT SETTLED: what a scalar Q means; is it q times the identity, or q added to every element of the covariance?
