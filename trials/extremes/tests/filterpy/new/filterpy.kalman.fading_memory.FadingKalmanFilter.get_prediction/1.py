import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


X = np.array([[2.0], [3.0]])
F = np.array([[1.0, 0.5], [0.0, 1.0]])
P = np.array([[4.0, 1.0], [1.0, 2.0]])
Q = np.array([[0.1, 0.02], [0.02, 0.3]])
B = np.array([[0.5], [2.0]])

# F x = [2 + 0.5*3, 3] = [3.5, 3]
FX = np.array([[3.5], [3.0]])
# F P = [[4.5, 2], [1, 2]]; F P F' = [[5.5, 2], [2, 2]]
# F P F' + Q = [[5.6, 2.02], [2.02, 2.3]]
PP = np.array([[5.6, 2.02], [2.02, 2.3]])


def make_filter(alpha=1.0, scale=1.0):
    kf = FadingKalmanFilter(alpha=alpha, dim_x=2, dim_z=1)
    kf.x = X * scale
    kf.F = F.copy()
    kf.P = P * scale**2
    kf.Q = Q * scale**2
    return kf


def check(result, expected_x, expected_P):
    x, P_pred = result
    assert np.shape(x) == (2, 1)
    assert np.shape(P_pred) == (2, 2)
    np.testing.assert_allclose(x, expected_x, rtol=1e-6)
    np.testing.assert_allclose(P_pred, expected_P, rtol=1e-6)


def test_prediction_without_control_matches_kalman_when_alpha_is_one():
    check(make_filter().get_prediction(), FX, PP)


def test_prediction_with_scalar_control_input():
    kf = make_filter()
    kf.B = B.copy()
    # B u = [0.5*4, 2*4] = [2, 8]; x = [3.5 + 2, 3 + 8]
    check(kf.get_prediction(u=np.array([[4.0]])), [[5.5], [11.0]], PP)


def test_prediction_with_vector_control_input():
    kf = make_filter()
    kf.B = np.array([[1.0, 2.0], [3.0, 4.0]])
    # B u = [1*5 + 2*6, 3*5 + 4*6] = [17, 39]; x = [3.5 + 17, 3 + 39]
    check(kf.get_prediction(u=np.array([[5.0], [6.0]])), [[20.5], [42.0]], PP)


def test_default_control_input_adds_nothing():
    kf = make_filter()
    kf.B = B.copy()
    check(kf.get_prediction(), FX, PP)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_prediction_in_very_small_and_very_large_units(scale):
    kf = make_filter(scale=scale)
    kf.B = B.copy()
    # state and control scale by s, covariances by s**2
    # x = [5.5, 11] * s; P = [[5.6, 2.02], [2.02, 2.3]] * s**2
    check(kf.get_prediction(u=np.array([[4.0 * scale]])),
          np.array([[5.5], [11.0]]) * scale,
          PP * scale**2)


@pytest.mark.parametrize("alpha", [1.0, 1.01])
def test_does_not_alter_filter_state(alpha):
    kf = make_filter(alpha=alpha)
    kf.B = B.copy()
    names = ["x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: np.array(getattr(kf, name), copy=True) for name in names}

    kf.get_prediction(u=np.array([[4.0]]))

    for name in names:
        np.testing.assert_array_equal(getattr(kf, name), before[name], err_msg=name)
    assert kf.alpha == pytest.approx(alpha, rel=1e-12)


def test_repeated_call_gives_same_result():
    kf = make_filter()
    check(kf.get_prediction(), FX, PP)
    check(kf.get_prediction(), FX, PP)


def test_second_call_uses_new_control_input():
    kf = make_filter()
    kf.B = B.copy()
    # x = [3.5 + 2, 3 + 8]
    check(kf.get_prediction(u=np.array([[4.0]])), [[5.5], [11.0]], PP)
    # x = [3.5 - 1, 3 - 4]
    check(kf.get_prediction(u=np.array([[-2.0]])), [[2.5], [-1.0]], PP)


def test_second_call_uses_new_state():
    kf = make_filter()
    kf.get_prediction()
    kf.x = np.array([[10.0], [-4.0]])
    # F x = [10 + 0.5*(-4), -4]
    check(kf.get_prediction(), [[8.0], [-4.0]], PP)


def test_second_call_uses_new_covariance():
    kf = make_filter()
    kf.get_prediction()
    kf.P = np.eye(2)
    # F F' + Q = [[1.25, 0.5], [0.5, 1]] + Q
    check(kf.get_prediction(), FX, [[1.35, 0.52], [0.52, 1.3]])


def test_second_call_uses_new_transition_matrix():
    kf = make_filter()
    kf.get_prediction()
    kf.F = np.eye(2)
    # x unchanged = [2, 3]; P + Q = [[4.1, 1.02], [1.02, 2.3]]
    check(kf.get_prediction(), X, [[4.1, 1.02], [1.02, 2.3]])


def test_second_call_uses_new_process_noise():
    kf = make_filter()
    kf.get_prediction()
    kf.Q = np.eye(2)
    # F P F' + I = [[5.5 + 1, 2], [2, 2 + 1]]
    check(kf.get_prediction(), FX, [[6.5, 2.0], [2.0, 3.0]])


def test_second_call_with_fading_matches_new_filter():
    kf = make_filter(alpha=1.01)
    kf.get_prediction()
    kf.P = np.eye(2)
    fresh = make_filter(alpha=1.01)
    fresh.P = np.eye(2)
    expected_x, expected_P = fresh.get_prediction()
    check(kf.get_prediction(), expected_x, expected_P)


# LOOKS WRONG: the attribute "S" is listed twice, the second time as "Inverse system uncertainty"; I would expect the second to be named "SI", since one name cannot hold both quantities.

# NOT SETTLED: how alpha enters the predicted covariance when alpha > 1; is it alpha**2 * F P F' + Q, alpha * F P F' + Q, or another form?
