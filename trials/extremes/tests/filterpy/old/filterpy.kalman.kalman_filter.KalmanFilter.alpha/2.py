import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_scalar(alpha=None):
    f = KalmanFilter(dim_x=1, dim_z=1)
    f.x = np.array([[0.0]])
    f.P = np.array([[1.0]])
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    f.R = np.array([[1.0]])
    f.Q = np.array([[0.0]])
    if alpha is not None:
        f.alpha = alpha
    return f


def run(f, zs):
    for z in zs:
        f.predict()
        f.update(z)
    return f


def test_alpha_default_is_one():
    f = KalmanFilter(dim_x=2, dim_z=1)
    # documented: 1.0 gives the normal Kalman filter
    assert f.alpha == pytest.approx(1.0)


@pytest.mark.parametrize("value", [1.0, 1.01, 1.02, 1.1])
def test_alpha_reads_back_the_setting(value):
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.alpha = value
    # the property is the setting itself, so it returns what was set
    assert f.alpha == pytest.approx(value)


def test_alpha_unchanged_by_predict_and_update():
    f = run(make_scalar(alpha=1.02), [2.0, 4.0, 3.0])
    # filtering does not alter the setting
    assert f.alpha == pytest.approx(1.02)


def test_alpha_is_per_instance():
    a = make_scalar(alpha=1.1)
    b = make_scalar()
    assert a.alpha == pytest.approx(1.1)
    assert b.alpha == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [None, 1.0])
def test_alpha_one_is_normal_kalman_scalar(alpha):
    f = make_scalar(alpha)

    f.predict()
    # P- = 1*1*1 + 0 = 1
    assert f.P[0, 0] == pytest.approx(1.0)
    f.update(2.0)
    # K = 1/(1+1) = 0.5; x = 0 + 0.5*(2-0) = 1; P = (1-0.5)*1 = 0.5
    assert f.x[0, 0] == pytest.approx(1.0)
    assert f.P[0, 0] == pytest.approx(0.5)

    f.predict()
    f.update(4.0)
    # K = 0.5/1.5 = 1/3; x = 1 + (4-1)/3 = 2; P = (2/3)*0.5 = 1/3
    assert f.x[0, 0] == pytest.approx(2.0)
    assert f.P[0, 0] == pytest.approx(1.0 / 3.0)


def test_alpha_one_is_normal_kalman_two_states():
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.x = np.array([[1.0], [2.0]])
    f.P = np.eye(2)
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.Q = np.diag([0.5, 0.5])
    f.R = np.array([[2.5]])
    f.alpha = 1.0

    f.predict()
    # x- = [1+2, 2] = [3, 2]
    np.testing.assert_allclose(f.x, [[3.0], [2.0]])
    # F F' = [[2, 1], [1, 1]]; + Q = [[2.5, 1], [1, 1.5]]
    np.testing.assert_allclose(f.P, [[2.5, 1.0], [1.0, 1.5]])

    f.update(5.0)
    # S = 2.5+2.5 = 5; K = [2.5, 1]/5 = [0.5, 0.2]; y = 5-3 = 2
    # x = [3+1, 2+0.4] = [4, 2.4]
    np.testing.assert_allclose(f.x, [[4.0], [2.4]])
    # P = P- - K S K' = [[2.5-1.25, 1-0.5], [1-0.5, 1.5-0.2]]
    np.testing.assert_allclose(f.P, [[1.25, 0.5], [0.5, 1.3]])


def test_alpha_above_one_inflates_prior_covariance():
    normal = make_scalar()
    fading = make_scalar(alpha=1.1)
    normal.predict()
    fading.predict()
    # normal P- = 1; fading memory trusts the past less, so P- > 1
    assert fading.P[0, 0] > normal.P[0, 0]


def test_alpha_above_one_weights_new_measurement_more():
    normal = run(make_scalar(), [0.0, 0.0])
    fading = run(make_scalar(alpha=1.1), [0.0, 0.0])
    normal.predict()
    fading.predict()
    normal.update(10.0)
    fading.update(10.0)
    # normal: P after two updates = 1/3, K = (1/3)/(4/3) = 0.25, x = 2.5
    assert normal.x[0, 0] == pytest.approx(2.5)
    # previous measurements (zeros) count for less, so x is nearer 10
    assert 2.5 < fading.x[0, 0] < 10.0


def test_alpha_above_one_reduces_influence_of_old_measurement():
    def influence(alpha):
        a = run(make_scalar(alpha), [0.0, 0.0, 0.0, 0.0])
        b = run(make_scalar(alpha), [10.0, 0.0, 0.0, 0.0])
        return abs(b.x[0, 0] - a.x[0, 0])

    # normal filter, prior mean and 4 measurements weigh equally: 10/5 = 2
    assert influence(1.0) == pytest.approx(2.0)
    # larger alpha means less influence of the old measurement
    assert influence(1.1) < influence(1.02) < influence(1.0)


def test_alpha_reset_to_one_restores_normal_filter():
    f = make_scalar(alpha=1.1)
    f.alpha = 1.0
    run(f, [2.0, 4.0])
    # same arithmetic as the normal filter: x = 2, P = 1/3
    assert f.x[0, 0] == pytest.approx(2.0)
    assert f.P[0, 0] == pytest.approx(1.0 / 3.0)


# LOOKS WRONG: "f.R = 5" is said to work, then "this must be a 2 dimensional array"; I would expect one rule, since the two statements contradict each other.
# LOOKS WRONG: compute_log_likelihood is documented as a constructor parameter (default True); I would expect it in __init__(self, dim_x, dim_z), or not documented, since the signature does not accept it.

# NOT SETTLED: No formula says how alpha enters the predicted covariance; is it alpha**2 * F P F' + Q, alpha * F P F' + Q, or a form that also scales Q?
