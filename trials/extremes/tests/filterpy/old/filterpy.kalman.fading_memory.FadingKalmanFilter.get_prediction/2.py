import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(alpha=1.0):
    f = FadingKalmanFilter(alpha, dim_x=2, dim_z=1)
    f.x = np.array([[2.0], [3.0]])
    f.P = np.array([[4.0, 1.0], [1.0, 2.0]])
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.Q = np.array([[0.5, 0.1], [0.1, 0.2]])
    f.H = np.array([[1.0, 0.0]])
    return f


def test_returns_state_and_covariance_pair_with_documented_shapes():
    result = make_filter().get_prediction()
    assert len(result) == 2
    x, P = result
    assert x.shape == (2, 1)  # (dim_x, 1)
    assert P.shape == (2, 2)  # (dim_x, dim_x)


def test_state_prediction_without_control_input():
    x, _ = make_filter().get_prediction()
    # Fx = [1*2 + 1*3, 0*2 + 1*3] = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])


def test_covariance_with_alpha_one_matches_kalman_filter():
    _, P = make_filter(alpha=1.0).get_prediction()
    # FP = [[4+1, 1+2], [1, 2]] = [[5, 3], [1, 2]]
    # FPF' = [[5+3, 3], [1+2, 2]] = [[8, 3], [3, 2]]
    # FPF' + Q = [[8+0.5, 3+0.1], [3+0.1, 2+0.2]]
    np.testing.assert_allclose(P, [[8.5, 3.1], [3.1, 2.2]])


def test_control_input_is_applied_through_B():
    f = make_filter()
    f.B = np.array([[0.5], [1.0]])
    x, P = f.get_prediction(u=np.array([[2.0]]))
    # Fx + Bu = [5 + 0.5*2, 3 + 1*2] = [6, 5]
    np.testing.assert_allclose(x, [[6.0], [5.0]])
    # control input is known, so covariance is still FPF' + Q
    np.testing.assert_allclose(P, [[8.5, 3.1], [3.1, 2.2]])


def test_vector_control_input():
    f = make_filter()
    f.B = np.array([[1.0, 2.0], [3.0, 4.0]])
    x, _ = f.get_prediction(u=np.array([[1.0], [-1.0]]))
    # Bu = [1-2, 3-4] = [-1, -1]; Fx + Bu = [5-1, 3-1] = [4, 2]
    np.testing.assert_allclose(x, [[4.0], [2.0]])


def test_default_B_means_control_input_has_no_effect():
    x, _ = make_filter().get_prediction(u=7.0)
    # B = 0 by default, so Fx + 0*7 = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])


@pytest.mark.parametrize("alpha", [1.01, 1.5, 3.0])
def test_fading_memory_does_not_change_predicted_state(alpha):
    x, _ = make_filter(alpha).get_prediction()
    # alpha discounts past information; the state still propagates as Fx = [5, 3]
    np.testing.assert_allclose(x, [[5.0], [3.0]])


@pytest.mark.parametrize("alpha", [1.01, 1.5, 3.0])
def test_fading_memory_increases_predicted_uncertainty(alpha):
    _, P = make_filter(alpha).get_prediction()
    # forgetting the past means more uncertainty than the alpha = 1 diagonal [8.5, 2.2]
    assert P[0, 0] > 8.5
    assert P[1, 1] > 2.2
    np.testing.assert_allclose(P, P.T)


@pytest.mark.parametrize("alpha", [1.0, 1.2])
def test_does_not_alter_filter(alpha):
    f = make_filter(alpha)
    f.B = np.array([[0.5], [1.0]])
    u = np.array([[2.0]])
    names = ["x", "P", "F", "Q", "B", "H", "x_prior", "P_prior",
             "x_post", "P_post"]
    before = {name: np.copy(getattr(f, name)) for name in names}

    f.get_prediction(u)

    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)
    np.testing.assert_array_equal(u, [[2.0]])
    assert f.alpha == pytest.approx(alpha)


def test_repeated_calls_give_the_same_prediction():
    f = make_filter(alpha=1.2)
    x1, P1 = f.get_prediction()
    x2, P2 = f.get_prediction()
    np.testing.assert_allclose(x2, x1)
    np.testing.assert_allclose(P2, P1)


@pytest.mark.parametrize("alpha", [1.0, 1.2])
def test_matches_what_predict_produces(alpha):
    f = make_filter(alpha)
    f.B = np.array([[0.5], [1.0]])
    u = np.array([[2.0]])
    x, P = f.get_prediction(u)

    f.predict(u)

    np.testing.assert_allclose(x, f.x)
    np.testing.assert_allclose(P, f.P)


# LOOKS WRONG: the attribute `S` is listed twice, the second time as "Inverse system uncertainty", where I would expect `SI`, because one name cannot hold both S and its inverse.

# NOT SETTLED: how `alpha` enters the predicted covariance is not stated; should it be alpha^2*FPF' + Q, alpha*FPF' + Q, or something else?
