import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_scalar(alpha=None, q=0.0, p=1.0, r=1.0):
    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([[0.0]])
    kf.F = np.array([[1.0]])
    kf.H = np.array([[1.0]])
    kf.P = np.array([[p]])
    kf.Q = np.array([[q]])
    kf.R = np.array([[r]])
    if alpha is not None:
        kf.alpha = alpha
    return kf


def make_cv(alpha=None):
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.array([[2.0], [1.0]])
    kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    kf.H = np.array([[1.0, 0.0]])
    kf.P = np.array([[4.0, 0.0], [0.0, 2.0]])
    kf.Q = np.array([[0.5, 0.0], [0.0, 0.25]])
    kf.R = np.array([[3.0]])
    if alpha is not None:
        kf.alpha = alpha
    return kf


def run(kf, zs):
    for z in zs:
        kf.predict()
        kf.update(np.array([[z]]))
    return kf.x[0, 0]


def test_default_alpha_is_one():
    # A newly built filter is a normal Kalman filter, i.e. alpha = 1.0
    kf = KalmanFilter(dim_x=2, dim_z=1)
    assert kf.alpha == pytest.approx(1.0)


@pytest.mark.parametrize("value", [1.0, 1.01, 1.02, 1.1])
def test_alpha_reads_back_the_value_set(value):
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.alpha = value
    assert kf.alpha == pytest.approx(value)


def test_alpha_can_be_reset_to_one():
    kf = make_cv(alpha=1.02)
    kf.alpha = 1.0
    assert kf.alpha == pytest.approx(1.0)
    kf.predict()
    # FPF' = [[4+2, 2], [2, 2]] = [[6, 2], [2, 2]]; + Q = [[6.5, 2], [2, 2.25]]
    np.testing.assert_allclose(kf.P, [[6.5, 2.0], [2.0, 2.25]])


def test_alpha_one_predict_is_normal_kalman():
    kf = make_cv(alpha=1.0)
    kf.predict()
    # x = Fx = [2+1, 1] = [3, 1]
    np.testing.assert_allclose(kf.x, [[3.0], [1.0]])
    # FPF' + Q = [[6, 2], [2, 2]] + diag(0.5, 0.25) = [[6.5, 2], [2, 2.25]]
    np.testing.assert_allclose(kf.P, [[6.5, 2.0], [2.0, 2.25]])


def test_alpha_one_update_is_normal_kalman():
    kf = make_cv(alpha=1.0)
    kf.predict()
    kf.update(np.array([[5.0]]))
    # S = 6.5 + 3 = 9.5; K = [6.5/9.5, 2/9.5]; y = 5 - 3 = 2
    # x = [3 + 2*6.5/9.5, 1 + 2*2/9.5]
    np.testing.assert_allclose(kf.x, [[3.0 + 13.0 / 9.5], [1.0 + 4.0 / 9.5]])
    # P = Pp - Pp H' H Pp / S
    # P00 = 6.5 - 6.5*6.5/9.5; P01 = 2 - 6.5*2/9.5; P11 = 2.25 - 2*2/9.5
    np.testing.assert_allclose(
        kf.P,
        [[6.5 - 42.25 / 9.5, 2.0 - 13.0 / 9.5],
         [2.0 - 13.0 / 9.5, 2.25 - 4.0 / 9.5]])


def test_alpha_one_weights_all_measurements_equally():
    # F=1, Q=0, P0=R=1, x0=0: normal KF gives x = sum(z) / (n + 1)
    x = run(make_scalar(alpha=1.0), [3.0, 6.0, 9.0])
    # (3 + 6 + 9) / 4 = 4.5
    assert x == pytest.approx(4.5)


def test_alpha_above_one_keeps_state_propagation():
    kf = make_cv(alpha=1.02)
    kf.predict()
    # x = Fx = [2+1, 1] = [3, 1]
    np.testing.assert_allclose(kf.x, [[3.0], [1.0]])


def test_alpha_above_one_inflates_prior_covariance():
    normal = make_cv(alpha=1.0)
    faded = make_cv(alpha=1.02)
    normal.predict()
    faded.predict()
    diff = faded.P - normal.P
    # Older information is discounted, so the prior is less certain
    assert np.all(np.diag(diff) > 0)
    assert np.all(np.linalg.eigvalsh(diff) >= -1e-12)


def test_larger_alpha_gives_larger_gain():
    gains = []
    for alpha in (1.0, 1.02, 1.1):
        kf = make_scalar(alpha=alpha)
        kf.predict()
        kf.update(np.array([[1.0]]))
        gains.append(kf.K[0, 0])
    # normal gain = P / (P + R) = 1 / 2
    assert gains[0] == pytest.approx(0.5)
    assert gains[0] < gains[1] < gains[2]


def test_alpha_above_one_reduces_influence_of_old_measurement():
    zs = [1.0] + [0.0] * 9
    normal = run(make_scalar(alpha=1.0), zs)
    faded = run(make_scalar(alpha=1.02), zs)
    # normal weight of first measurement = 1 / (10 + 1)
    assert normal == pytest.approx(1.0 / 11.0)
    assert 0.0 < faded < normal


def test_alpha_above_one_favours_recent_over_old():
    old = run(make_scalar(alpha=1.02), [1.0] + [0.0] * 9)
    recent = run(make_scalar(alpha=1.02), [0.0] * 9 + [1.0])
    # with alpha = 1 both weights would be 1/11; fading favours the recent one
    assert recent > 1.0 / 11.0 > old

# NOT SETTLED: the documentation gives no formula for how alpha enters the prediction; is the prior covariance alpha**2 * F P F' + Q, alpha * F P F' + Q, or something else?
