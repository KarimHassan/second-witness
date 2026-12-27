import numpy as np
import pytest
from numpy.testing import assert_allclose

from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def make_1d(q=0.0, r=1.0, p=1.0, x=0.0, dt=1.0, fx=None):
    if fx is None:
        def fx(state, dt):
            return state.copy()

    def hx(state):
        return state.copy()

    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    kf = UnscentedKalmanFilter(dim_x=1, dim_z=1, dt=dt, hx=hx, fx=fx, points=points)
    kf.x = np.array([x])
    kf.P = np.array([[p]])
    kf.Q = np.array([[q]])
    kf.R = np.array([[r]])
    return kf


def meas(*values):
    return [None if v is None else np.array([v], dtype=float) for v in values]


def check_1d(result, xs, ps):
    means, covs = result
    n = len(xs)
    assert len(means) == n
    assert len(covs) == n
    assert_allclose(np.asarray(means).reshape(n), xs, rtol=1e-6)
    assert_allclose(np.asarray(covs).reshape(n), ps, rtol=1e-6)


def test_constant_state_two_measurements():
    kf = make_1d()
    # k1: K = 1/(1+1) = 1/2; x = 0 + (2-0)/2 = 1; P = 1/2
    # k2: K = .5/1.5 = 1/3; x = 1 + (4-1)/3 = 2; P = 1/3
    check_1d(kf.batch_filter(meas(2, 4)), [1.0, 2.0], [0.5, 1 / 3])


def test_process_noise_is_included():
    kf = make_1d(q=1.0)
    # k1: P- = 2; K = 2/3; x = 4/3; P = 2/3
    # k2: P- = 5/3; K = 5/8; x = 4/3 + 5/8*(4 - 4/3) = 3; P = 5/8
    check_1d(kf.batch_filter(meas(2, 4)), [4 / 3, 3.0], [2 / 3, 5 / 8])


def test_missing_measurement_only_predicts():
    kf = make_1d(q=1.0)
    # k1: x = 4/3; P = 2/3
    # k2: no z, so x = 4/3; P = 2/3 + 1 = 5/3
    # k3: P- = 8/3; K = 8/11; x = 4/3 + 8/11*(4 - 4/3) = 36/11; P = 8/11
    check_1d(kf.batch_filter(meas(2, None, 4)),
             [4 / 3, 4 / 3, 36 / 11], [2 / 3, 5 / 3, 8 / 11])


def test_per_epoch_measurement_noise():
    kf = make_1d(r=100.0)
    Rs = [np.array([[1.0]]), np.array([[0.5]])]
    # k1: R=1; x = 1; P = .5
    # k2: R=.5; K = .5/1 = .5; x = 1 + .5*(4-1) = 2.5; P = .25
    check_1d(kf.batch_filter(meas(2, 4), Rs=Rs), [1.0, 2.5], [0.5, 0.25])


def drift(state, dt):
    return state + dt


def test_default_dt_is_used_each_epoch():
    kf = make_1d(dt=2.0, fx=drift)
    # k1: x- = 2; x = 2 + (4-2)/2 = 3; P = .5
    # k2: x- = 5; x = 5 + (8-5)/3 = 6; P = 1/3
    check_1d(kf.batch_filter(meas(4, 8)), [3.0, 6.0], [0.5, 1 / 3])


def test_list_of_dts():
    kf = make_1d(dt=100.0, fx=drift)
    # k1: dt=1; x- = 1; x = 1 + (3-1)/2 = 2; P = .5
    # k2: dt=3; x- = 5; x = 5 + (7-5)/3 = 17/3; P = 1/3
    check_1d(kf.batch_filter(meas(3, 7), dts=[1.0, 3.0]),
             [2.0, 17 / 3], [0.5, 1 / 3])


def test_scalar_dts():
    kf = make_1d(dt=100.0, fx=drift)
    # k1: x- = 2; x = 3; P = .5
    # k2: x- = 5; x = 5 + (8-5)/3 = 6; P = 1/3
    check_1d(kf.batch_filter(meas(4, 8), dts=2.0), [3.0, 6.0], [0.5, 1 / 3])


def test_constant_velocity_two_states():
    def fx(state, dt):
        return np.array([state[0] + dt * state[1], state[1]])

    def hx(state):
        return np.array([state[0]])

    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(dim_x=2, dim_z=1, dt=1.0, hx=hx, fx=fx, points=points)
    kf.x = np.array([0.0, 1.0])
    kf.P = np.eye(2)
    kf.Q = np.zeros((2, 2))
    kf.R = np.array([[1.0]])
    means, covs = kf.batch_filter(meas(3))
    # x- = [1, 1]; P- = [[2,1],[1,1]]; S = 3; K = [2/3, 1/3]; y = 2
    # x = [1 + 4/3, 1 + 2/3] = [7/3, 5/3]
    # P = P- - K S K' = [[2/3, 1/3], [1/3, 2/3]]
    assert_allclose(np.asarray(means).reshape(1, 2), [[7 / 3, 5 / 3]], rtol=1e-6)
    assert_allclose(np.asarray(covs), [[[2 / 3, 1 / 3], [1 / 3, 2 / 3]]], rtol=1e-6)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_extreme_units(s):
    kf = make_1d(q=s**2, r=s**2, p=s**2)
    # same as the unit case with q=1, scaled: x by s, P by s^2
    # x = [4/3, 3]*s; P = [2/3, 5/8]*s^2
    check_1d(kf.batch_filter(meas(2 * s, 4 * s)),
             [4 / 3 * s, 3 * s], [2 / 3 * s**2, 5 / 8 * s**2])


def test_second_call_continues_from_current_state():
    kf = make_1d()
    # first: x = 1; P = .5
    check_1d(kf.batch_filter(meas(2)), [1.0], [0.5])
    # second: K = 1/3; x = 1 + (4-1)/3 = 2; P = 1/3
    check_1d(kf.batch_filter(meas(4)), [2.0], [1 / 3])


def test_second_call_after_changing_R_and_Q():
    kf = make_1d()
    # x = .5*2 = 1; P = .5
    check_1d(kf.batch_filter(meas(2)), [1.0], [0.5])
    kf.x = np.array([0.0])
    kf.P = np.array([[1.0]])
    kf.R = np.array([[3.0]])
    kf.Q = np.array([[2.0]])
    # P- = 3; K = 3/6 = .5; x = 1; P = 1.5
    check_1d(kf.batch_filter(meas(2)), [1.0], [1.5])


def test_saver_called_after_every_epoch():
    class Recorder:
        def __init__(self, kf):
            self.kf = kf
            self.xs = []

        def save(self):
            self.xs.append(np.array(self.kf.x, copy=True))

    kf = make_1d()
    saver = Recorder(kf)
    kf.batch_filter(meas(2, 4), saver=saver)
    assert len(saver.xs) == 2
    # states after each update: 1, then 1 + (4-1)/3 = 2
    assert_allclose(np.asarray(saver.xs).reshape(2), [1.0, 2.0], rtol=1e-6)


# LOOKS WRONG: the example unpacks `(mu, cov, _, _) = ukf.batch_filter(...)`, I would expect `(mu, cov) = ...`, because Returns lists only means and covariance.
# LOOKS WRONG: means is stated as shape (n,dim_x,1), I would expect (n,dim_x), because x is documented as array(dim_x) and the text indexes means[k,:] as the state.
# LOOKS WRONG: state_add is described as a function that "subtracts two state vectors", I would expect "adds", because it defaults to np.add and computes x + K@y.
# LOOKS WRONG: batch_filter's UT is described as for sigma points passed through hx, I would expect the text to say whether it also covers fx, because batch_filter runs predict as well as update and both accept UT.
