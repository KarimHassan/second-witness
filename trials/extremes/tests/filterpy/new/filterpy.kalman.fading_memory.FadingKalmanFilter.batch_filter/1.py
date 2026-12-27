import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter

RTOL = 1e-6


def make_1d(alpha=1.0, s=1.0):
    """1-D random walk, expressed in units scaled by s."""
    f = FadingKalmanFilter(alpha=alpha, dim_x=1, dim_z=1)
    f.x = np.array([[0.0]])
    f.P = np.array([[3.0]]) * s**2
    f.Q = np.array([[1.0]]) * s**2
    f.R = np.array([[2.0]]) * s**2
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    return f


def meas(*values, s=1.0):
    return [None if v is None else np.array([[v * s]]) for v in values]


def check_1d(result, means, covs, means_p, covs_p, s=1.0):
    n = len(means)
    expected = (
        np.array(means).reshape(n, 1, 1) * s,
        np.array(covs).reshape(n, 1, 1) * s**2,
        np.array(means_p).reshape(n, 1, 1) * s,
        np.array(covs_p).reshape(n, 1, 1) * s**2,
    )
    assert len(result) == 4
    for got, want in zip(result, expected):
        assert got.shape == want.shape
        np.testing.assert_allclose(got.astype(float), want, rtol=RTOL, atol=0)


# Predict then update, alpha=1 (identical to the Kalman filter).
# k=0: prior x=0, P=3+1=4; S=4+2=6; K=4/6=2/3; x=2/3*6=4; P=(1/3)*4=4/3
# k=1: prior x=4, P=4/3+1=7/3; S=7/3+2=13/3; K=7/13;
#      x=4+7/13*(9-4)=87/13; P=(6/13)*(7/3)=14/13
EXPECTED = dict(
    means=[4.0, 87 / 13],
    covs=[4 / 3, 14 / 13],
    means_p=[0.0, 4.0],
    covs_p=[4.0, 7 / 3],
)


def test_predict_then_update_is_default():
    check_1d(make_1d().batch_filter(meas(6.0, 9.0)), **EXPECTED)


def test_update_first():
    # k=0: S=3+2=5; K=3/5; x=3/5*6=18/5; P=(2/5)*3=6/5; prior x=18/5, P=6/5+1=11/5
    # k=1: S=11/5+2=21/5; K=11/21; x=18/5+11/21*(9-18/5)=45/7;
    #      P=(10/21)*(11/5)=22/21; prior x=45/7, P=22/21+1=43/21
    result = make_1d().batch_filter(meas(6.0, 9.0), update_first=True)
    check_1d(result,
             means=[18 / 5, 45 / 7],
             covs=[6 / 5, 22 / 21],
             means_p=[18 / 5, 45 / 7],
             covs_p=[11 / 5, 43 / 21])


def test_two_state_one_step():
    f = FadingKalmanFilter(alpha=1.0, dim_x=2, dim_z=1)
    f.x = np.array([[0.0], [0.0]])
    f.P = np.eye(2)
    f.Q = np.zeros((2, 2))
    f.R = np.array([[1.0]])
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])

    means, covs, means_p, covs_p = f.batch_filter(meas(3.0))

    assert means.shape == (1, 2, 1)
    assert covs.shape == (1, 2, 2)
    assert means_p.shape == (1, 2, 1)
    assert covs_p.shape == (1, 2, 2)
    # prior x = F*[0,0] = [0,0]
    np.testing.assert_allclose(means_p[0].astype(float), [[0.0], [0.0]])
    # prior P = F I F' = [[2,1],[1,1]]
    np.testing.assert_allclose(covs_p[0], [[2.0, 1.0], [1.0, 1.0]], rtol=RTOL)
    # S=2+1=3; K=[2/3,1/3]; x=K*3=[2,1]
    np.testing.assert_allclose(means[0].astype(float), [[2.0], [1.0]], rtol=RTOL)
    # P = prior - K S K' = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    np.testing.assert_allclose(covs[0], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]],
                               rtol=RTOL)


def test_missing_measurement():
    # k=0: prior x=0, P=4; no measurement, so posterior = prior
    # k=1: prior x=0, P=4+1=5; S=7; K=5/7; x=5/7*6=30/7; P=(2/7)*5=10/7
    result = make_1d().batch_filter(meas(None, 6.0))
    check_1d(result,
             means=[0.0, 30 / 7],
             covs=[4.0, 10 / 7],
             means_p=[0.0, 0.0],
             covs_p=[4.0, 5.0])


def test_Rs_with_none_falls_back_to_self_R():
    # k=0: prior P=4; R=4; K=1/2; x=3; P=2
    # k=1: prior x=3, P=3; R=self.R=2; K=3/5; x=3+3/5*6=33/5; P=(2/5)*3=6/5
    result = make_1d().batch_filter(meas(6.0, 9.0),
                                    Rs=[np.array([[4.0]]), None])
    check_1d(result,
             means=[3.0, 33 / 5],
             covs=[2.0, 6 / 5],
             means_p=[0.0, 3.0],
             covs_p=[4.0, 3.0])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_change_of_units(s):
    # Same problem as EXPECTED: states scale by s, covariances by s**2
    result = make_1d(s=s).batch_filter(meas(6.0, 9.0, s=s))
    check_1d(result, s=s, **EXPECTED)


def test_second_call_after_changing_R():
    f = make_1d()
    zs = meas(6.0, 9.0)
    check_1d(f.batch_filter(zs), **EXPECTED)

    f.x = np.array([[0.0]])
    f.P = np.array([[3.0]])
    f.R = np.array([[4.0]])
    # k=0: prior P=4; S=8; K=1/2; x=3; P=2
    # k=1: prior x=3, P=3; S=7; K=3/7; x=3+3/7*6=39/7; P=(4/7)*3=12/7
    check_1d(f.batch_filter(zs),
             means=[3.0, 39 / 7],
             covs=[2.0, 12 / 7],
             means_p=[0.0, 3.0],
             covs_p=[4.0, 3.0])


def test_second_call_with_new_measurements():
    f = make_1d()
    f.batch_filter(meas(6.0, 9.0))

    f.x = np.array([[0.0]])
    f.P = np.array([[3.0]])
    # prior P=4; K=2/3; x=2/3*12=8; P=4/3
    check_1d(f.batch_filter(meas(12.0)),
             means=[8.0], covs=[4 / 3], means_p=[0.0], covs_p=[4.0])


def test_alpha_above_one_weights_new_measurement_more():
    means, covs, means_p, covs_p = make_1d(alpha=1.5).batch_filter(meas(6.0))
    # alpha=1 gives prior P=4 and x=4; forgetting the past must inflate the
    # prior covariance and pull the estimate closer to the measurement z=6
    assert covs_p[0, 0, 0] > 4.0
    assert 4.0 < means[0, 0, 0] < 6.0


# LOOKS WRONG: `S` is documented twice, the second time as "Inverse system uncertainty"; I would expect that entry to be named `SI`, since one attribute cannot hold both S and its inverse.
# LOOKS WRONG: batch_filter says measurements are at each time step `self.dt`; I would expect no mention of it, since the class documents no `dt` attribute.

# NOT SETTLED: how does alpha enter the predicted covariance when alpha > 1: alpha**2 * F P F' + Q, alpha * F P F' + Q, or another formula?
