import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(alpha=1.0):
    f = FadingKalmanFilter(alpha=alpha, dim_x=2, dim_z=1)
    f.x = np.array([[2.0], [3.0]])
    f.P = np.array([[4.0, 1.0], [1.0, 2.0]])
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.Q = np.array([[0.5, 0.1], [0.1, 0.2]])
    f.H = np.array([[1.0, 0.0]])
    return f


def test_returns_state_and_covariance_with_expected_shapes():
    x, P = make_filter().get_prediction()
    assert x.shape == (2, 1)
    assert P.shape == (2, 2)


def test_state_prediction_without_control():
    x, _ = make_filter().get_prediction()
    # Fx = [1*2 + 1*3, 0*2 + 1*3] = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])


def test_covariance_with_alpha_one_matches_kalman_filter():
    _, P = make_filter(alpha=1.0).get_prediction()
    # FP = [[4+1, 1+2], [1, 2]] = [[5, 3], [1, 2]]
    # FPF' = [[5+3, 3], [1+2, 2]] = [[8, 3], [3, 2]]
    # FPF' + Q = [[8.5, 3.1], [3.1, 2.2]]
    np.testing.assert_allclose(P, [[8.5, 3.1], [3.1, 2.2]])


def test_state_prediction_with_single_control_input():
    f = make_filter()
    f.B = np.array([[0.5], [1.0]])
    x, _ = f.get_prediction(u=np.array([[4.0]]))
    # Fx + Bu = [5, 3] + [0.5*4, 1*4] = [7, 7]
    np.testing.assert_allclose(x, [[7.0], [7.0]])


def test_state_prediction_with_vector_control_input():
    f = make_filter()
    f.B = np.array([[1.0, 2.0], [0.0, -1.0]])
    x, _ = f.get_prediction(u=np.array([[3.0], [0.5]]))
    # Bu = [1*3 + 2*0.5, 0*3 - 1*0.5] = [4, -0.5]
    # Fx + Bu = [5 + 4, 3 - 0.5] = [9, 2.5]
    np.testing.assert_allclose(x, [[9.0], [2.5]])


def test_control_input_does_not_change_covariance():
    f = make_filter()
    f.B = np.array([[0.5], [1.0]])
    _, P = f.get_prediction(u=np.array([[4.0]]))
    # control is a known input, so P = FPF' + Q = [[8.5, 3.1], [3.1, 2.2]]
    np.testing.assert_allclose(P, [[8.5, 3.1], [3.1, 2.2]])


def test_default_B_means_control_has_no_effect():
    x, _ = make_filter().get_prediction(u=5.0)
    # B = 0, so Fx + 0*5 = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])


def test_one_dimensional_filter():
    f = FadingKalmanFilter(alpha=1.0, dim_x=1, dim_z=1)
    f.x = np.array([[3.0]])
    f.P = np.array([[5.0]])
    f.F = np.array([[2.0]])
    f.Q = np.array([[0.25]])
    x, P = f.get_prediction()
    # x = 2*3 = 6
    np.testing.assert_allclose(x, [[6.0]])
    # P = 2*5*2 + 0.25 = 20.25
    np.testing.assert_allclose(P, [[20.25]])


@pytest.mark.parametrize("alpha", [1.0, 1.01, 2.0])
def test_does_not_alter_filter_state(alpha):
    f = make_filter(alpha)
    f.B = np.array([[0.5], [1.0]])
    names = ["x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: np.copy(getattr(f, name)) for name in names}
    f.get_prediction(u=np.array([[4.0]]))
    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)


@pytest.mark.parametrize("alpha", [1.0, 1.01, 2.0])
def test_repeated_calls_give_same_result(alpha):
    f = make_filter(alpha)
    x1, P1 = f.get_prediction()
    x2, P2 = f.get_prediction()
    np.testing.assert_allclose(x1, x2)
    np.testing.assert_allclose(P1, P2)


@pytest.mark.parametrize("alpha", [1.01, 2.0])
def test_fading_memory_state_prediction_and_symmetric_covariance(alpha):
    x, P = make_filter(alpha).get_prediction()
    # state transition is still Fx = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])
    np.testing.assert_allclose(P, P.T)


# LOOKS WRONG: the attribute "S" is listed twice, the second time as "Inverse system uncertainty"; I would expect a different name such as "SI" for the second, since one attribute cannot be both S and its inverse.

# NOT SETTLED: how alpha enters the predicted covariance is not stated; should it be alpha**2 * F P F' + Q, alpha * F P F' + Q, or something else when alpha > 1?
