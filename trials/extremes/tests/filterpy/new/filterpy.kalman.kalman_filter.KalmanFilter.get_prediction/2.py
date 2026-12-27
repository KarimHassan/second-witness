import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


X = np.array([2.0, 3.0])
F = np.array([[1.0, 0.5], [0.0, 1.0]])
P = np.array([[4.0, 1.0], [1.0, 2.0]])
Q = np.array([[0.5, 0.1], [0.1, 0.25]])
B = np.array([[0.5], [1.0]])

# F x = [1*2 + 0.5*3, 0*2 + 1*3] = [3.5, 3]
EXPECTED_X = np.array([3.5, 3.0])
# F P = [[4.5, 2], [1, 2]]; F P F' = [[5.5, 2], [2, 2]]; + Q = [[6, 2.1], [2.1, 2.25]]
EXPECTED_P = np.array([[6.0, 2.1], [2.1, 2.25]])


def make_filter(x=X, P_=P, F_=F, Q_=Q, B_=None, alpha=None):
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.array(x, dtype=float)
    kf.P = np.array(P_, dtype=float)
    kf.F = np.array(F_, dtype=float)
    kf.Q = np.array(Q_, dtype=float)
    if B_ is not None:
        kf.B = np.array(B_, dtype=float)
    if alpha is not None:
        kf.alpha = alpha
    return kf


def check(result, expected_x, expected_P):
    x, P_ = result
    assert x.shape == np.shape(expected_x)
    assert P_.shape == np.shape(expected_P)
    np.testing.assert_allclose(x, expected_x, rtol=1e-9, atol=0)
    np.testing.assert_allclose(P_, expected_P, rtol=1e-9, atol=0)


def test_prediction_with_stored_matrices():
    check(make_filter().get_prediction(), EXPECTED_X, EXPECTED_P)


def test_prediction_with_column_state():
    kf = make_filter(x=X.reshape(2, 1))
    # same arithmetic as EXPECTED_X, as a column
    check(kf.get_prediction(), EXPECTED_X.reshape(2, 1), EXPECTED_P)


def test_control_input_with_stored_B():
    kf = make_filter(B_=B)
    # B u = [0.5*4, 1*4] = [2, 4]; x = [3.5+2, 3+4] = [5.5, 7]
    check(kf.get_prediction(u=np.array([4.0])), [5.5, 7.0], EXPECTED_P)


def test_control_input_with_column_vectors():
    kf = make_filter(x=X.reshape(2, 1), B_=B)
    # B u = [2, 4]; x = [5.5, 7]
    check(kf.get_prediction(u=np.array([[4.0]])), [[5.5], [7.0]], EXPECTED_P)


def test_B_argument_overrides_stored_B():
    kf = make_filter(B_=B)
    B2 = np.array([[1.0], [2.0]])
    # B2 u = [4, 8]; x = [3.5+4, 3+8] = [7.5, 11]
    check(kf.get_prediction(u=np.array([4.0]), B=B2), [7.5, 11.0], EXPECTED_P)


def test_omitted_u_means_no_control():
    kf = make_filter(B_=B)
    # u defaults to 0, so x = F x = [3.5, 3]
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)


def test_F_argument_overrides_stored_F():
    F2 = np.array([[1.0, 2.0], [0.0, 1.0]])
    # F2 x = [2 + 2*3, 3] = [8, 3]
    # F2 P = [[6, 5], [1, 2]]; F2 P F2' = [[16, 5], [5, 2]]; + Q
    check(make_filter().get_prediction(F=F2),
          [8.0, 3.0], [[16.5, 5.1], [5.1, 2.25]])


def test_Q_argument_overrides_stored_Q():
    Q2 = np.array([[1.0, 0.0], [0.0, 3.0]])
    # F P F' + Q2 = [[5.5+1, 2], [2, 2+3]]
    check(make_filter().get_prediction(Q=Q2),
          EXPECTED_X, [[6.5, 2.0], [2.0, 5.0]])


def test_scalar_Q_in_one_dimension():
    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([3.0])
    kf.F = np.array([[2.0]])
    kf.P = np.array([[5.0]])
    # x = 2*3 = 6; P = 2*5*2 + 0.5 = 20.5
    check(kf.get_prediction(Q=0.5), [6.0], [[20.5]])


def test_does_not_modify_object():
    kf = make_filter(B_=B)
    names = ["x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: np.copy(getattr(kf, name)) for name in names}
    kf.get_prediction(u=np.array([4.0]), F=2 * F, Q=3 * Q, B=2 * B)
    for name in names:
        np.testing.assert_array_equal(getattr(kf, name), before[name])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_prediction_in_other_units(s):
    kf = make_filter(x=s * X, P_=s**2 * P, Q_=s**2 * Q, B_=B)
    # state scales by s, covariances by s**2
    # x = s*[3.5+2, 3+4] = s*[5.5, 7]; P = s**2 * [[6, 2.1], [2.1, 2.25]]
    check(kf.get_prediction(u=np.array([4.0 * s])),
          s * np.array([5.5, 7.0]), s**2 * EXPECTED_P)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_control_matrix_very_small_or_large(s):
    kf = make_filter(x=s * X, B_=s * B)
    # x = F (s X) + (s B) 4 = s*[5.5, 7]; P = F P F' + Q is unchanged
    check(kf.get_prediction(u=np.array([4.0])),
          s * np.array([5.5, 7.0]), EXPECTED_P)


@pytest.mark.parametrize(
    "name, value",
    [
        ("x", np.array([-1.0, 5.0])),
        ("P", np.array([[9.0, 2.0], [2.0, 3.0]])),
        ("F", np.array([[1.0, 2.0], [0.0, 1.0]])),
        ("Q", np.array([[1.0, 0.0], [0.0, 3.0]])),
        ("B", np.array([[1.0], [2.0]])),
        ("alpha", 1.5),
    ],
)
def test_second_call_after_change_matches_new_object(name, value):
    u = np.array([4.0])
    kf = make_filter(B_=B)
    kf.get_prediction(u=u)
    setattr(kf, name, value)

    fresh = make_filter(B_=B)
    setattr(fresh, name, value)

    expected_x, expected_P = fresh.get_prediction(u=u)
    check(kf.get_prediction(u=u), expected_x, expected_P)


def test_second_call_with_different_u():
    kf = make_filter(B_=B)
    kf.get_prediction(u=np.array([4.0]))
    # B u = [-1, -2]; x = [3.5-1, 3-2] = [2.5, 1]
    check(kf.get_prediction(u=np.array([-2.0])), [2.5, 1.0], EXPECTED_P)


def test_alpha_one_is_normal_kalman_filter():
    check(make_filter(alpha=1.0).get_prediction(), EXPECTED_X, EXPECTED_P)


def test_alpha_above_one_inflates_prior_covariance_only():
    x, P_ = make_filter(alpha=1.02).get_prediction()
    # state propagation is F x = [3.5, 3]
    np.testing.assert_allclose(x, EXPECTED_X, rtol=1e-9, atol=0)
    # fading memory: less weight on the past, so variances exceed [6, 2.25]
    assert np.all(np.diag(P_) > np.diag(EXPECTED_P))


# LOOKS WRONG: the example pairs F=[[1,1],[0,1]] with Q_discrete_white_noise(dt=0.1), I would expect the same time step in both, and that F implies dt=1.
# LOOKS WRONG: `f.R = 5` is shown as valid but the next note says R "must be a 2 dimensional array", I would expect one rule, since these contradict each other.
# LOOKS WRONG: compute_log_likelihood is listed as a constructor parameter, I would expect it to be absent or in the signature, since __init__(self, dim_x, dim_z) does not take it.
# NOT SETTLED: the docs attribute fading memory to Dan Simon but give no formula, so is the predicted covariance alpha**2 * F P F' + Q or something else?
# NOT SETTLED: for dim_x > 1, does a scalar Q mean Q times the identity or Q added to every element?
