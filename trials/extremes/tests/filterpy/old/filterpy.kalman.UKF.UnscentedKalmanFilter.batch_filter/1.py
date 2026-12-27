import numpy as np
import pytest
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def fx_shift(x, dt):
    return x + 2.0 * dt


def hx_identity(x):
    return np.array(x, dtype=float)


def make_scalar_filter(dt=1.0):
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    kf = UnscentedKalmanFilter(dim_x=1, dim_z=1, dt=dt, hx=hx_identity,
                               fx=fx_shift, points=points)
    kf.x = np.array([0.0])
    kf.P = np.array([[1.0]])
    kf.Q = np.array([[1.0]])
    kf.R = np.array([[2.0]])
    return kf


def meas(*values):
    return [None if v is None else np.array([float(v)]) for v in values]


def check(result, expected_x, expected_P):
    means = np.asarray(result[0], dtype=float)
    covs = np.asarray(result[1], dtype=float)
    n = len(expected_x)
    assert means.shape[0] == n
    assert means.size == n
    assert covs.shape == (n, 1, 1)
    np.testing.assert_allclose(means.reshape(n), expected_x, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(covs.reshape(n), expected_P, rtol=1e-8, atol=1e-10)


def test_returns_posterior_mean_and_covariance_each_step():
    kf = make_scalar_filter()
    result = kf.batch_filter(meas(3, 6))
    # k0: prior x=0+2=2, P=1+1=2; K=2/(2+2)=0.5; x=2+0.5*(3-2)=2.5; P=2-0.5*2=1
    # k1: prior x=4.5, P=2; K=0.5; x=4.5+0.5*(6-4.5)=5.25; P=1
    check(result, [2.5, 5.25], [1.0, 1.0])


def test_filter_is_left_at_last_epoch():
    kf = make_scalar_filter()
    kf.batch_filter(meas(3, 6))
    # same arithmetic as above: final x=5.25, P=1
    np.testing.assert_allclose(kf.x, [5.25])
    np.testing.assert_allclose(kf.P, [[1.0]])


@pytest.mark.parametrize("as_array", [False, True])
def test_per_epoch_Rs(as_array):
    kf = make_scalar_filter()
    Rs = [np.array([[2.0]]), np.array([[6.0]])]
    if as_array:
        Rs = np.array(Rs)
    result = kf.batch_filter(meas(3, 6), Rs=Rs)
    # k0 (R=2): x=2.5, P=1
    # k1 (R=6): prior x=4.5, P=2; K=2/8=0.25; x=4.5+0.25*1.5=4.875; P=2-0.25*2=1.5
    check(result, [2.5, 4.875], [1.0, 1.5])


def test_per_epoch_dts():
    kf = make_scalar_filter()
    result = kf.batch_filter(meas(3, 6), dts=[0.5, 2.0])
    # k0: prior x=0+2*0.5=1, P=2; K=0.5; x=1+0.5*(3-1)=2; P=1
    # k1: prior x=2+2*2=6, P=2; K=0.5; x=6+0.5*(6-6)=6; P=1
    check(result, [2.0, 6.0], [1.0, 1.0])


def test_scalar_dts():
    kf = make_scalar_filter(dt=1.0)
    result = kf.batch_filter(meas(3, 6), dts=0.5)
    # k0: prior x=1, P=2; x=1+0.5*2=2; P=1
    # k1: prior x=2+1=3, P=2; x=3+0.5*3=4.5; P=1
    check(result, [2.0, 4.5], [1.0, 1.0])


def test_default_dt_is_filter_dt():
    kf = make_scalar_filter(dt=0.5)
    result = kf.batch_filter(meas(3, 6))
    # k0: prior x=1, P=2; x=1+0.5*2=2; P=1
    # k1: prior x=3, P=2; x=3+0.5*3=4.5; P=1
    check(result, [2.0, 4.5], [1.0, 1.0])


def test_missing_measurement_in_middle():
    kf = make_scalar_filter()
    result = kf.batch_filter(meas(3, None, 9))
    # k0: x=2.5, P=1
    # k1: no measurement, predict only: x=2.5+2=4.5, P=1+1=2
    # k2: prior x=6.5, P=3; K=3/5=0.6; x=6.5+0.6*2.5=8; P=3-0.6*3=1.2
    check(result, [2.5, 4.5, 8.0], [1.0, 2.0, 1.2])


def test_missing_first_measurement():
    kf = make_scalar_filter()
    result = kf.batch_filter(meas(None, 6))
    # k0: predict only: x=2, P=2
    # k1: prior x=4, P=3; K=3/5=0.6; x=4+0.6*2=5.2; P=3-0.6*3=1.2
    check(result, [2.0, 5.2], [2.0, 1.2])


def test_saver_called_after_every_epoch():
    class Recorder:
        def __init__(self, kf):
            self.kf = kf
            self.xs = []

        def save(self):
            self.xs.append(np.array(self.kf.x, dtype=float).copy())

    kf = make_scalar_filter()
    saver = Recorder(kf)
    kf.batch_filter(meas(3, None, 9), saver=saver)
    # one call per epoch, after that epoch: x = 2.5, 4.5, 8 (see missing-measurement test)
    assert len(saver.xs) == 3
    np.testing.assert_allclose(np.ravel(saver.xs), [2.5, 4.5, 8.0])


def test_custom_UT_with_documented_signature():
    calls = []

    def ut(sigmas, Wm, Wc, noise_cov):
        calls.append(1)
        x = Wm @ sigmas
        d = sigmas - x
        return x, d.T @ np.diag(Wc) @ d + noise_cov

    kf = make_scalar_filter()
    result = kf.batch_filter(meas(3, 6), UT=ut)
    assert calls
    # an ordinary unscented transform must reproduce x=2.5, 5.25 and P=1, 1
    check(result, [2.5, 5.25], [1.0, 1.0])


def test_two_state_linear_system_matches_kalman_equations():
    dt = 0.5
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([0.1, 0.2])
    R = np.array([[0.5]])

    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(
        dim_x=2, dim_z=1, dt=dt, points=points,
        fx=lambda x, step: np.array([x[0] + step * x[1], x[1]]),
        hx=lambda x: np.array([x[0]]))
    kf.x = np.array([0.0, 1.0])
    kf.P = np.eye(2)
    kf.Q = Q.copy()
    kf.R = R.copy()

    zs = [np.array([0.7]), np.array([1.1]), np.array([1.4])]
    result = kf.batch_filter(zs)

    x = np.array([0.0, 1.0])
    P = np.eye(2)
    xs, Ps = [], []
    for z in zs:
        x = F @ x                        # linear prior mean: F x
        P = F @ P @ F.T + Q              # linear prior covariance: F P F' + Q
        S = H @ P @ H.T + R              # innovation covariance
        K = P @ H.T @ np.linalg.inv(S)   # gain
        x = x + K @ (z - H @ x)          # posterior mean
        P = P - K @ S @ K.T              # posterior covariance
        xs.append(x)
        Ps.append(P)

    np.testing.assert_allclose(np.asarray(result[0]).reshape(3, 2), xs, rtol=1e-8)
    np.testing.assert_allclose(result[1], Ps, rtol=1e-8, atol=1e-10)


# LOOKS WRONG: the example unpacks `(mu, cov, _, _)` from batch_filter, I would expect `(mu, cov)`, because the Returns section lists only means and covariance.
# LOOKS WRONG: means is documented as shape (n,dim_x,1), I would expect (n,dim_x), because x is documented as array(dim_x) and the text indexes `means[k,:]` as the state.
# LOOKS WRONG: state_add is described as a function that "subtracts two state vectors", I would expect "adds", because its default is np.add and it computes x + K@y.
