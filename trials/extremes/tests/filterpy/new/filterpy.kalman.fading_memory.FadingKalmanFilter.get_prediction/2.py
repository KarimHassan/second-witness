import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(alpha=1.0, scale=1.0):
    """2-state filter. `scale` changes the units of the state and control."""
    f = FadingKalmanFilter(alpha=alpha, dim_x=2, dim_z=1)
    f.x = np.array([[2.0], [4.0]]) * scale
    f.P = np.array([[4.0, 1.0], [1.0, 2.0]]) * scale**2
    f.Q = np.array([[0.5, 0.0], [0.0, 0.25]]) * scale**2
    f.F = np.array([[1.0, 0.5], [0.0, 1.0]])
    f.B = np.array([[0.125], [0.5]])
    f.H = np.array([[1.0, 0.0]])
    return f


# F x = [2 + 0.5*4, 4] = [4, 4]
X_NO_CONTROL = np.array([[4.0], [4.0]])
# F x + B*8 = [4 + 0.125*8, 4 + 0.5*8] = [5, 8]
X_CONTROL = np.array([[5.0], [8.0]])
# F P = [[4 + 0.5*1, 1 + 0.5*2], [1, 2]] = [[4.5, 2], [1, 2]]
# F P F' = [[4.5 + 0.5*2, 2], [1 + 0.5*2, 2]] = [[5.5, 2], [2, 2]]
# F P F' + Q = [[5.5 + 0.5, 2], [2, 2 + 0.25]] = [[6, 2], [2, 2.25]]
P_KALMAN = np.array([[6.0, 2.0], [2.0, 2.25]])


def test_prediction_with_control_matches_kalman_when_alpha_is_one():
    f = make_filter()
    x, P = f.get_prediction(u=np.array([[8.0]]))
    assert x.shape == (2, 1)
    assert P.shape == (2, 2)
    np.testing.assert_allclose(x, X_CONTROL, rtol=1e-12)
    np.testing.assert_allclose(P, P_KALMAN, rtol=1e-12)


def test_prediction_without_control():
    x, P = make_filter().get_prediction()
    assert x.shape == (2, 1)
    np.testing.assert_allclose(x, X_NO_CONTROL, rtol=1e-12)
    np.testing.assert_allclose(P, P_KALMAN, rtol=1e-12)


def test_omitted_control_with_two_control_inputs():
    f = make_filter()
    f.B = np.array([[1.0, 2.0], [3.0, 4.0]])
    x, _ = f.get_prediction()
    # no control input, so x = F x = [4, 4], still a (2, 1) column
    assert x.shape == (2, 1)
    np.testing.assert_allclose(x, X_NO_CONTROL, rtol=1e-12)


def test_two_control_inputs():
    f = make_filter()
    f.B = np.array([[1.0, 2.0], [3.0, 4.0]])
    x, _ = f.get_prediction(u=np.array([[1.0], [2.0]]))
    # B u = [1*1 + 2*2, 3*1 + 4*2] = [5, 11]; F x + B u = [9, 15]
    np.testing.assert_allclose(x, np.array([[9.0], [15.0]]), rtol=1e-12)


def test_default_model_matrices():
    f = FadingKalmanFilter(alpha=1.0, dim_x=2, dim_z=1)
    f.x = np.array([[3.0], [-7.0]])
    f.F = np.eye(2)
    x, P = f.get_prediction()
    # F = I, so x is unchanged; P = I I I' + I = 2 I
    np.testing.assert_allclose(x, np.array([[3.0], [-7.0]]), rtol=1e-12)
    np.testing.assert_allclose(P, np.array([[2.0, 0.0], [0.0, 2.0]]), rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_values(scale):
    f = make_filter(scale=scale)
    x, P = f.get_prediction(u=np.array([[8.0]]) * scale)
    # state is linear in the units: [5, 8] * scale
    np.testing.assert_allclose(x, X_CONTROL * scale, rtol=1e-6)
    # covariance is quadratic in the units: [[6, 2], [2, 2.25]] * scale^2
    np.testing.assert_allclose(P, P_KALMAN * scale**2, rtol=1e-6)


def test_does_not_alter_filter_state():
    f = make_filter(alpha=1.02)
    names = ["x", "P", "Q", "F", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: np.copy(getattr(f, name)) for name in names}
    f.get_prediction(u=np.array([[8.0]]))
    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name])


def test_repeated_call_gives_same_result():
    f = make_filter(alpha=1.02)
    u = np.array([[8.0]])
    x1, P1 = f.get_prediction(u=u)
    x1, P1 = x1.copy(), P1.copy()
    x2, P2 = f.get_prediction(u=u)
    np.testing.assert_allclose(x2, x1, rtol=1e-12)
    np.testing.assert_allclose(P2, P1, rtol=1e-12)


def test_second_call_uses_new_state_and_covariance():
    f = make_filter()
    f.get_prediction(u=np.array([[8.0]]))
    f.x = np.array([[6.0], [-2.0]])
    f.P = np.eye(2)
    x, P = f.get_prediction(u=np.array([[8.0]]))
    # F x + B*8 = [6 - 1 + 1, -2 + 4] = [6, 2]
    np.testing.assert_allclose(x, np.array([[6.0], [2.0]]), rtol=1e-12)
    # F F' + Q = [[1.25 + 0.5, 0.5], [0.5, 1 + 0.25]]
    np.testing.assert_allclose(P, np.array([[1.75, 0.5], [0.5, 1.25]]), rtol=1e-12)


def test_second_call_uses_new_control():
    f = make_filter()
    f.get_prediction(u=np.array([[8.0]]))
    x, P = f.get_prediction(u=np.array([[-16.0]]))
    # F x + B*(-16) = [4 - 2, 4 - 8] = [2, -4]
    np.testing.assert_allclose(x, np.array([[2.0], [-4.0]]), rtol=1e-12)
    np.testing.assert_allclose(P, P_KALMAN, rtol=1e-12)


def test_fading_memory_does_not_change_state_prediction():
    x, _ = make_filter(alpha=1.5).get_prediction(u=np.array([[8.0]]))
    np.testing.assert_allclose(x, X_CONTROL, rtol=1e-12)


def test_fading_memory_increases_predicted_uncertainty():
    _, P = make_filter(alpha=1.5).get_prediction()
    # forgetting the past means more uncertainty than the alpha = 1 values 6 and 2.25
    assert P[0, 0] > 6.0
    assert P[1, 1] > 2.25


def test_agrees_with_predict():
    u = np.array([[8.0]])
    x, P = make_filter(alpha=1.5).get_prediction(u=u)
    other = make_filter(alpha=1.5)
    other.predict(u=u)
    np.testing.assert_allclose(x, other.x, rtol=1e-12)
    np.testing.assert_allclose(P, other.P, rtol=1e-12)


# LOOKS WRONG: the attribute list names "S" twice, the second as "Inverse system uncertainty"; I would expect "SI" there, because one name cannot hold both S and its inverse.

# NOT SETTLED: how alpha enters the predicted covariance when alpha > 1; should it be alpha^2 F P F' + Q, alpha F P F' + Q, or something else?
