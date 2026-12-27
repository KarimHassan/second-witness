import numpy as np
import pytest

from filterpy.kalman import JulierSigmaPoints, MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def make_scalar(Q=0.0, R=1.0):
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    kf = UnscentedKalmanFilter(
        dim_x=1, dim_z=1, dt=1.0,
        hx=lambda x: np.array([x[0]]),
        fx=lambda x, dt: np.array([x[0]]),
        points=points)
    kf.x = np.array([0.0])
    kf.P = np.array([[1.0]])
    kf.Q = np.array([[Q]])
    kf.R = np.array([[R]])
    return kf


def make_cv(dt=1.0):
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(
        dim_x=2, dim_z=1, dt=dt,
        hx=lambda x: np.array([x[0]]),
        fx=lambda x, dt: np.array([x[0] + dt * x[1], x[1]]),
        points=points)
    kf.x = np.array([0.0, 0.0])
    kf.P = np.eye(2)
    kf.Q = np.zeros((2, 2))
    kf.R = np.array([[1.0]])
    return kf


def run(kf, zs, **kwargs):
    out = kf.batch_filter(zs, **kwargs)
    n, d = len(zs), len(kf.x)
    means = np.asarray(out[0], dtype=float).reshape(n, d)
    covs = np.asarray(out[1], dtype=float).reshape(n, d, d)
    return means, covs


def meas(*values):
    return [None if v is None else np.array([float(v)]) for v in values]


def test_constant_state_posteriors_at_each_step():
    means, covs = run(make_scalar(), meas(1, 2, 3))
    # k1: K=1/(1+1)=1/2; x=0+1/2*1=0.5; P=1/2
    # k2: K=.5/1.5=1/3; x=.5+1/3*1.5=1; P=1/3
    # k3: K=(1/3)/(4/3)=1/4; x=1+1/4*2=1.5; P=1/4
    np.testing.assert_allclose(means[:, 0], [0.5, 1.0, 1.5])
    np.testing.assert_allclose(covs[:, 0, 0], [1 / 2, 1 / 3, 1 / 4])


def test_self_R_used_when_Rs_is_none():
    means, covs = run(make_scalar(R=4.0), meas(5))
    # K=1/(1+4)=0.2; x=0.2*5=1; P=(1-0.2)*1=0.8
    np.testing.assert_allclose(means, [[1.0]])
    np.testing.assert_allclose(covs, [[[0.8]]])


@pytest.mark.parametrize("as_array", [False, True])
def test_per_epoch_Rs(as_array):
    Rs = [np.array([[1.0]]), np.array([[3.0]])]
    if as_array:
        Rs = np.array(Rs)
    means, covs = run(make_scalar(R=100.0), meas(1, 2), Rs=Rs)
    # k1 (R=1): x=0.5, P=0.5
    # k2 (R=3): K=.5/3.5=1/7; x=.5+1.5/7=5/7; P=.5*6/7=3/7
    np.testing.assert_allclose(means[:, 0], [0.5, 5 / 7])
    np.testing.assert_allclose(covs[:, 0, 0], [0.5, 3 / 7])


def test_missing_measurement_only_predicts():
    means, covs = run(make_scalar(), meas(1, None, 2))
    # k1: x=.5, P=.5
    # k2: no measurement, Q=0, so x=.5, P=.5
    # k3: K=.5/1.5=1/3; x=.5+1.5/3=1; P=1/3
    np.testing.assert_allclose(means[:, 0], [0.5, 0.5, 1.0])
    np.testing.assert_allclose(covs[:, 0, 0], [0.5, 0.5, 1 / 3])


def test_all_missing_accumulates_process_noise():
    means, covs = run(make_scalar(Q=0.25), meas(None, None))
    # x stays 0; P=1+.25=1.25, then 1.25+.25=1.5
    np.testing.assert_allclose(means[:, 0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(covs[:, 0, 0], [1.25, 1.5])


def test_position_measurement_updates_velocity():
    means, covs = run(make_cv(), meas(3))
    # prior x=[0,0], P=FF'=[[2,1],[1,1]]; S=2+1=3; K=[2/3,1/3]
    # x=K*3=[2,1]
    # P=P-K S K'=[[2-4/3,1-2/3],[1-2/3,1-1/3]]=[[2/3,1/3],[1/3,2/3]]
    np.testing.assert_allclose(means, [[2.0, 1.0]])
    np.testing.assert_allclose(covs, [[[2 / 3, 1 / 3], [1 / 3, 2 / 3]]])


def test_default_dt_is_filter_dt():
    kf = make_cv(dt=0.5)
    kf.x = np.array([0.0, 2.0])
    means, _ = run(kf, meas(None, None))
    # pos: 0+.5*2=1, then 1+.5*2=2
    np.testing.assert_allclose(means, [[1.0, 2.0], [2.0, 2.0]])


def test_list_of_dts():
    kf = make_cv()
    kf.x = np.array([0.0, 1.0])
    means, covs = run(kf, meas(None, None), dts=[1.0, 2.0])
    # pos: 0+1*1=1, then 1+2*1=3
    np.testing.assert_allclose(means, [[1.0, 1.0], [3.0, 1.0]])
    # P1=[[1,1],[0,1]] I [[1,0],[1,1]]=[[2,1],[1,1]]
    # P2=[[1,2],[0,1]] P1 [[1,0],[2,1]]=[[10,3],[3,1]]
    np.testing.assert_allclose(covs, [[[2, 1], [1, 1]], [[10, 3], [3, 1]]])


def test_scalar_dts():
    kf = make_cv()
    kf.x = np.array([0.0, 1.0])
    means, _ = run(kf, meas(None, None), dts=2.0)
    # pos: 0+2*1=2, then 2+2*1=4
    np.testing.assert_allclose(means, [[2.0, 1.0], [4.0, 1.0]])


def test_nonlinear_process_moments():
    kf = UnscentedKalmanFilter(
        dim_x=1, dim_z=1, dt=1.0,
        hx=lambda x: x,
        fx=lambda x, dt: x ** 2,
        points=JulierSigmaPoints(1, kappa=2.0))
    kf.x = np.array([1.0])
    kf.P = np.array([[1.0]])
    kf.Q = np.array([[0.0]])
    means, covs = run(kf, [None])
    # points 1, 1+-sqrt(3); weights 2/3, 1/6, 1/6
    # mean = 2/3*1 + 1/6*((4+2sqrt3)+(4-2sqrt3)) = 2
    # var = 2/3*(1-2)^2 + 1/6*((2+2sqrt3)^2+(2-2sqrt3)^2) = 2/3+32/6 = 6
    np.testing.assert_allclose(means, [[2.0]])
    np.testing.assert_allclose(covs, [[[6.0]]])


def test_custom_UT_with_documented_signature():
    def ut(sigmas, Wm, Wc, noise_cov):
        mean = np.dot(Wm, sigmas)
        diff = sigmas - mean
        cov = diff.T @ np.diag(Wc) @ diff
        if noise_cov is not None:
            cov = cov + noise_cov
        return mean, cov

    means, covs = run(make_scalar(), meas(1, 2), UT=ut)
    # same linear recursion: x=.5, 1; P=1/2, 1/3
    np.testing.assert_allclose(means[:, 0], [0.5, 1.0])
    np.testing.assert_allclose(covs[:, 0, 0], [0.5, 1 / 3])


def test_saver_called_after_every_epoch():
    kf = make_scalar()

    class Recorder:
        def __init__(self):
            self.states = []

        def save(self):
            self.states.append(float(kf.x[0]))

    saver = Recorder()
    run(kf, meas(1, None, 2), saver=saver)
    # posteriors: .5, .5 (missing), 1
    np.testing.assert_allclose(saver.states, [0.5, 0.5, 1.0])


def test_final_filter_state_matches_last_output():
    kf = make_scalar()
    means, covs = run(kf, meas(1, 2, 3))
    # third posterior: x=1.5, P=0.25
    np.testing.assert_allclose(kf.x, [1.5])
    np.testing.assert_allclose(kf.P, [[0.25]])
    np.testing.assert_allclose(means[-1], kf.x)
    np.testing.assert_allclose(covs[-1], kf.P)


# LOOKS WRONG: the batch_filter example unpacks `(mu, cov, _, _)`, I would expect `(mu, cov)`, because Returns lists only means and covariance.
# LOOKS WRONG: means has shape (n,dim_x,1), I would expect (n,dim_x), because x is documented as array(dim_x) and `means[k,:]` is called the state.
# LOOKS WRONG: state_add "subtracts two state vectors", I would expect "adds", because it defaults to np.add and computes x + K@y.
# LOOKS WRONG: "359-1 degreees is 2", I would expect -2, because the residual x - y wrapped to a half circle is 358 - 360 = -2.
# LOOKS WRONG: the residual example returns the scalar `a[0] - b[0]`, I would expect a vector of differences, because residuals are taken between state or measurement vectors.
# NOT SETTLED: with nonzero Q, should the sigma points passed through hx be redrawn from the prior covariance (including Q) or reused from fx (excluding Q)? The two give different posteriors.
