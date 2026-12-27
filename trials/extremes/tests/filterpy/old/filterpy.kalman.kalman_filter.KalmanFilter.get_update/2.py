import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter(x, P, H, R):
    x = np.array(x, dtype=float)
    H = np.array(H, dtype=float)
    kf = KalmanFilter(dim_x=x.shape[0], dim_z=H.shape[0])
    kf.x = x
    kf.P = np.array(P, dtype=float)
    kf.H = H
    kf.R = np.array(R, dtype=float)
    return kf


def check(result, expected_x, expected_P):
    x, P = result
    expected_x = np.array(expected_x, dtype=float)
    assert np.size(x) == expected_x.size
    np.testing.assert_allclose(np.ravel(x), expected_x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(P, np.array(expected_P, dtype=float), rtol=1e-12, atol=1e-12)


def test_scalar_state_scalar_measurement():
    kf = make_filter([[10.0]], [[4.0]], [[1.0]], [[1.0]])
    # y = 15 - 10 = 5; S = 4 + 1 = 5; K = 4/5 = 0.8
    # x = 10 + 0.8*5 = 14; P = (1 - 0.8)*4 = 0.8
    check(kf.get_update(15.0), [14.0], [[0.8]])


@pytest.mark.parametrize("z", [7.0, [7.0], np.array([7.0]), np.array([[7.0]])])
def test_position_velocity_accepts_z_forms(z):
    kf = make_filter([[2.0], [1.0]], [[4.0, 2.0], [2.0, 3.0]], [[1.0, 0.0]], [[1.0]])
    # y = 7 - 2 = 5; S = 4 + 1 = 5; K = [4, 2]/5 = [0.8, 0.4]
    # x = [2 + 0.8*5, 1 + 0.4*5] = [6, 3]
    # P = [[4-0.8*4, 2-0.8*2], [2-0.4*4, 3-0.4*2]] = [[0.8, 0.4], [0.4, 2.2]]
    check(kf.get_update(z), [6.0, 3.0], [[0.8, 0.4], [0.4, 2.2]])


def test_one_dimensional_state_with_scalar_z():
    kf = make_filter([2.0, 1.0], [[4.0, 2.0], [2.0, 3.0]], [[1.0, 0.0]], [[1.0]])
    # same arithmetic as above: x = [6, 3], P = [[0.8, 0.4], [0.4, 2.2]]
    check(kf.get_update(7.0), [6.0, 3.0], [[0.8, 0.4], [0.4, 2.2]])


@pytest.mark.parametrize("z", [[6.0, 6.0], np.array([6.0, 6.0]), np.array([[6.0], [6.0]])])
def test_two_dimensional_diagonal_measurement(z):
    kf = make_filter([[1.0], [2.0]], [[4.0, 0.0], [0.0, 9.0]],
                     [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 3.0]])
    # y = [5, 4]; S = diag(4+1, 9+3) = diag(5, 12); K = diag(4/5, 9/12)
    # x = [1 + 0.8*5, 2 + 0.75*4] = [5, 5]
    # P = diag((1-0.8)*4, (1-0.75)*9) = diag(0.8, 2.25)
    check(kf.get_update(z), [5.0, 5.0], [[0.8, 0.0], [0.0, 2.25]])


def test_measurement_of_sum_of_states():
    kf = make_filter([[0.0], [0.0]], [[2.0, 0.0], [0.0, 3.0]], [[1.0, 1.0]], [[5.0]])
    # y = 10; S = 2 + 3 + 5 = 10; K = [2, 3]/10 = [0.2, 0.3]
    # x = [0.2*10, 0.3*10] = [2, 3]
    # P = P - K*[2, 3] = [[2-0.4, -0.6], [-0.6, 3-0.9]] = [[1.6, -0.6], [-0.6, 2.1]]
    check(kf.get_update(10.0), [2.0, 3.0], [[1.6, -0.6], [-0.6, 2.1]])


def test_correlated_state_full_innovation_covariance():
    kf = make_filter([[0.0], [0.0]], [[2.0, 1.0], [1.0, 2.0]],
                     [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
    # S = [[3, 1], [1, 3]]; S^-1 = [[3, -1], [-1, 3]]/8
    # K = P S^-1 = [[5, 1], [1, 5]]/8
    # x = K [8, 0] = [5, 1]
    # H = I and R = I, so P_post = K R = [[0.625, 0.125], [0.125, 0.625]]
    check(kf.get_update([8.0, 0.0]), [5.0, 1.0], [[0.625, 0.125], [0.125, 0.625]])


def test_does_not_alter_filter_state():
    kf = make_filter([[2.0], [1.0]], [[4.0, 2.0], [2.0, 3.0]], [[1.0, 0.0]], [[1.0]])
    kf.predict()
    kf.update(3.0)
    kf.predict()
    names = ["x", "P", "F", "H", "R", "Q", "x_prior", "P_prior",
             "x_post", "P_post", "z", "y", "K", "S", "SI"]
    before = {name: np.array(getattr(kf, name), copy=True) for name in names}

    kf.get_update(7.0)

    for name in names:
        np.testing.assert_array_equal(np.array(getattr(kf, name)), before[name], err_msg=name)


def test_repeated_calls_give_same_result():
    kf = make_filter([[10.0]], [[4.0]], [[1.0]], [[1.0]])
    # x = 10 + 0.8*(15 - 10) = 14; P = 0.2*4 = 0.8, on both calls
    check(kf.get_update(15.0), [14.0], [[0.8]])
    check(kf.get_update(15.0), [14.0], [[0.8]])


def test_result_after_predict():
    kf = make_filter([[0.0], [2.0]], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]], [[2.0]])
    kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    kf.Q = np.zeros((2, 2))
    kf.predict()
    # prior x = F x = [2, 2]; prior P = F F' = [[2, 1], [1, 1]]
    # y = 6 - 2 = 4; S = 2 + 2 = 4; K = [2, 1]/4 = [0.5, 0.25]
    # x = [2 + 0.5*4, 2 + 0.25*4] = [4, 3]
    # P = [[2-0.5*2, 1-0.5*1], [1-0.25*2, 1-0.25*1]] = [[1, 0.5], [0.5, 0.75]]
    check(kf.get_update(6.0), [4.0, 3.0], [[1.0, 0.5], [0.5, 0.75]])


# LOOKS WRONG: the class example says `f.R = 5` is allowed and then that R "must be a 2 dimensional array", where one rule is expected, because these two statements conflict for dim_z=1.
# LOOKS WRONG: `compute_log_likelihood` is documented as a constructor parameter, but the outline shows `__init__(self, dim_x, dim_z)`, so either the signature or the parameter list appears to be out of date.
# NOT SETTLED: `get_update` defaults to `z=None` without saying what it means; should it return the current (x, P) unchanged, or is it an error?
