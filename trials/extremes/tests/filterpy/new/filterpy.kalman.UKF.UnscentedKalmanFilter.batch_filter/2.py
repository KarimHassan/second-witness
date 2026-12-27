import numpy as np
import pytest

from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def fx_cv(x, dt):
    return np.array([x[0] + dt * x[1], x[1]])


def hx_pos(x):
    return np.array([x[0]])


def make_cv(s=1.0, q=None):
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = UnscentedKalmanFilter(dim_x=2, dim_z=1, dt=1.0, hx=hx_pos, fx=fx_cv,
                               points=points)
    kf.x = np.array([1.0, 2.0]) * s
    kf.P = np.array([[2.0, 1.0], [1.0, 2.0]]) * s**2
    kf.R = np.array([[1.0]]) * s**2
    kf.Q = np.zeros((2, 2)) if q is None else np.array(q) * s**2
    return kf


def make_scalar():
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    kf = UnscentedKalmanFilter(dim_x=1, dim_z=1, dt=1.0,
                               hx=lambda x: np.array([x[0]]),
                               fx=lambda x, dt: np.array([x[0]]),
                               points=points)
    kf.x = np.array([0.0])
    kf.P = np.array([[4.0]])
    kf.R = np.array([[4.0]])
    kf.Q = np.array([[0.0]])
    return kf


def check(result, means, covs, rtol=1e-8):
    got_means, got_covs = result
    means = np.array(means, dtype=float)
    covs = np.array(covs, dtype=float)
    assert len(got_means) == len(means)
    assert np.shape(got_covs) == covs.shape
    np.testing.assert_allclose(np.reshape(got_means, means.shape), means,
                               rtol=rtol)
    np.testing.assert_allclose(got_covs, covs, rtol=rtol)


def test_scalar_constant_state():
    kf = make_scalar()
    result = kf.batch_filter([np.array([2.0]), np.array([4.0]), np.array([6.0])])
    # Q=0, R=P0=4: mean_k = sum(z)/(k+1), P_k = 4/(k+1)
    means = [[1.0],   # 2/2
             [2.0],   # (2+4)/3
             [3.0]]   # (2+4+6)/4
    covs = [[[2.0]],      # 4/2
            [[4.0 / 3]],  # 4/3
            [[1.0]]]      # 4/4
    check(result, means, covs)


@pytest.mark.parametrize("s", [1.0, 1e-12, 1e12])
def test_constant_velocity_at_several_scales(s):
    kf = make_cv(s)
    result = kf.batch_filter([np.array([10.0 * s]), np.array([38.0 * s])])
    # step 1: x-=[1+2, 2]=[3,2]; P-=FPF'=[[6,3],[3,2]]; S=6+1=7; K=[6/7,3/7]
    #         y=10-3=7; x=[3+6, 2+3]=[9,5]
    #         P=P- - KSK'=[[6-36/7, 3-18/7],[3-18/7, 2-9/7]]
    # step 2: x-=[14,5]; P-=[[17/7,8/7],[8/7,5/7]]; S=24/7; K=[17/24,1/3]
    #         y=38-14=24; x=[14+17, 5+8]=[31,13]
    #         P=[[17/7*7/24, 8/7*7/24],[8/7*7/24, 5/7-64/168]]
    means = np.array([[9.0, 5.0], [31.0, 13.0]]) * s
    covs = np.array([[[6 / 7, 3 / 7], [3 / 7, 5 / 7]],
                     [[17 / 24, 1 / 3], [1 / 3, 1 / 3]]]) * s**2
    check(result, means, covs)


def test_all_missing_measurements_only_predict_and_add_q():
    kf = make_cv(q=[[1.0, 0.0], [0.0, 2.0]])
    result = kf.batch_filter([None, None])
    means = [[3.0, 2.0],   # [1+2, 2]
             [5.0, 2.0]]   # [3+2, 2]
    covs = [[[7.0, 3.0], [3.0, 4.0]],    # [[6,3],[3,2]] + diag(1,2)
            [[18.0, 7.0], [7.0, 6.0]]]   # F[[7,3],[3,4]]F'=[[17,7],[7,4]], + Q
    check(result, means, covs)


def test_missing_first_measurement_keeps_prior():
    kf = make_cv()
    result = kf.batch_filter([None, np.array([22.0])])
    # step 1: prior x=[3,2], P=[[6,3],[3,2]]
    # step 2: x-=[5,2]; P-=F P F'=[[14,5],[5,2]]; S=15; y=22-5=17
    #         K=[14/15,1/3]; x=[5+14*17/15, 2+17/3]
    #         P=[[14-196/15, 5-70/15],[5-70/15, 2-25/15]]
    means = [[3.0, 2.0], [313 / 15, 23 / 3]]
    covs = [[[6.0, 3.0], [3.0, 2.0]],
            [[14 / 15, 1 / 3], [1 / 3, 1 / 3]]]
    check(result, means, covs)


def test_dts_list_is_passed_to_predict():
    kf = make_cv()
    result = kf.batch_filter([None, None], dts=[2.0, 0.5])
    means = [[5.0, 2.0],   # [1+2*2, 2]
             [6.0, 2.0]]   # [5+0.5*2, 2]
    covs = [[[14.0, 5.0], [5.0, 2.0]],   # F(2) P0 F(2)'
            [[19.5, 6.0], [6.0, 2.0]]]   # F(.5) P1 F(.5)'
    check(result, means, covs)


def test_scalar_dts_applies_to_every_epoch():
    kf = make_cv()
    result = kf.batch_filter([None, None], dts=2.0)
    means = [[5.0, 2.0],   # [1+4, 2]
             [9.0, 2.0]]   # [5+4, 2]
    covs = [[[14.0, 5.0], [5.0, 2.0]],   # F(2) P0 F(2)'
            [[42.0, 9.0], [9.0, 2.0]]]   # F(2) P1 F(2)'
    check(result, means, covs)


@pytest.mark.parametrize("as_array", [False, True])
def test_per_epoch_Rs_override_self_R(as_array):
    kf = make_scalar()
    kf.R = np.array([[100.0]])
    Rs = [np.array([[4.0]]), np.array([[1.0]])]
    if as_array:
        Rs = np.array(Rs)
    result = kf.batch_filter([np.array([2.0]), np.array([4.0])], Rs=Rs)
    # step 1: K=4/8; x=1; P=2.  step 2: K=2/3; x=1+2/3*3=3; P=2/3
    check(result, [[1.0], [3.0]], [[[2.0]], [[2.0 / 3]]])


def test_second_call_after_changing_R():
    zs = [np.array([2.0]), np.array([4.0])]
    kf = make_scalar()
    # R=4: x=1, P=2; then x=2, P=4/3
    check(kf.batch_filter(zs), [[1.0], [2.0]], [[[2.0]], [[4.0 / 3]]])
    kf.x = np.array([0.0])
    kf.P = np.array([[4.0]])
    kf.R = np.array([[12.0]])
    # K=4/16: x=.5, P=3; K=3/15: x=.5+.2*3.5=1.2, P=2.4
    check(kf.batch_filter(zs), [[0.5], [1.2]], [[[3.0]], [[2.4]]])


def test_second_call_continues_from_current_estimate():
    kf = make_cv()
    kf.batch_filter([np.array([10.0])])
    result = kf.batch_filter([np.array([38.0])])
    # same as step 2 of the two-step constant velocity case
    check(result, [[31.0, 13.0]], [[[17 / 24, 1 / 3], [1 / 3, 1 / 3]]])


def test_saver_called_after_every_epoch():
    kf = make_cv()

    class Recorder:
        def __init__(self):
            self.states = []

        def save(self):
            self.states.append(np.array(kf.x, dtype=float).copy())

    saver = Recorder()
    kf.batch_filter([np.array([10.0]), np.array([38.0])], saver=saver)
    assert len(saver.states) == 2
    # posterior states from the two-step constant velocity case
    np.testing.assert_allclose(saver.states, [[9.0, 5.0], [31.0, 13.0]],
                               rtol=1e-8)


def test_nonlinear_matches_predict_update_loop():
    def make():
        kf = make_cv(q=[[0.1, 0.0], [0.0, 0.1]])
        kf.hx = lambda x: np.array([x[0] + 0.05 * x[0]**2])
        return kf

    zs = [np.array([3.5]), None, np.array([9.0])]
    manual = make()
    means, covs = [], []
    for z in zs:
        manual.predict()
        manual.update(z)
        means.append(manual.x.copy())
        covs.append(manual.P.copy())
    check(make().batch_filter(zs), means, covs)

# LOOKS WRONG: the batch_filter example unpacks `(mu, cov, _, _)` from batch_filter, but Returns lists only means and covariance, so that unpacking should be `(mu, cov)`.
# LOOKS WRONG: means is documented as shape (n,dim_x,1), but x is documented as a (dim_x,) vector and `means[k,:]` as the state, so I would expect (n,dim_x).
# LOOKS WRONG: state_add is described as a function that "subtracts two state vectors", but it should add them, since its default is np.add and it computes x + K@y.
# LOOKS WRONG: the residual documentation says "359-1 degrees is 2", but the wrapped difference 359 - 1 is -2 degrees under the a - b convention given.
# NOT SETTLED: with nonzero Q, are sigma points redrawn from the prior (including Q) before hx, or are the propagated fx points reused, which leaves Q out of the innovation and cross covariances?
# NOT SETTLED: does batch_filter's UT replace the unscented transform only for the hx points, as its description says, or also for the fx points in predict?
