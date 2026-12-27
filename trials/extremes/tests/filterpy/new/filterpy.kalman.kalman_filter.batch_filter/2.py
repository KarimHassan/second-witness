import numpy as np
import pytest
from numpy.testing import assert_allclose

from filterpy.kalman.kalman_filter import batch_filter


def col(*values):
    return np.array([[float(v)] for v in values])


def mat(value):
    return np.array([[float(value)]])


def run_scalar(zs=(1.0, 2.0), scale=1.0, r=1.0, update_first=False):
    n = len(zs)
    return batch_filter(
        col(0.0),
        mat(scale**2),
        [col(z * scale) for z in zs],
        [mat(1.0)] * n,
        [mat(scale**2)] * n,
        [mat(1.0)] * n,
        [mat(r * scale**2)] * n,
        update_first=update_first,
    )


def check(result, means, covs, means_p, covs_p, scale=1.0):
    expected = (
        np.array(means).reshape(-1, 1, 1) * scale,
        np.array(covs).reshape(-1, 1, 1) * scale**2,
        np.array(means_p).reshape(-1, 1, 1) * scale,
        np.array(covs_p).reshape(-1, 1, 1) * scale**2,
    )
    assert len(result) == 4
    for got, want in zip(result, expected):
        assert got.shape == want.shape
        assert_allclose(got, want, rtol=1e-6)


def test_predict_then_update():
    # step 0: prior x=0, P=1+1=2; K=2/3; x=0+2/3*(1-0)=2/3; P=(1-2/3)*2=2/3
    # step 1: prior x=2/3, P=2/3+1=5/3; K=(5/3)/(8/3)=5/8
    #         x=2/3+5/8*(2-2/3)=3/2; P=(3/8)*(5/3)=5/8
    check(
        run_scalar(),
        means=[2 / 3, 3 / 2],
        covs=[2 / 3, 5 / 8],
        means_p=[0.0, 2 / 3],
        covs_p=[2.0, 5 / 3],
    )


def test_update_then_predict():
    # step 0: K=1/(1+1)=1/2; x=1/2; P=1/2; prediction x=1/2, P=1/2+1=3/2
    # step 1: K=(3/2)/(5/2)=3/5; x=1/2+3/5*(2-1/2)=7/5; P=(2/5)*(3/2)=3/5
    #         prediction x=7/5, P=3/5+1=8/5
    check(
        run_scalar(update_first=True),
        means=[1 / 2, 7 / 5],
        covs=[1 / 2, 3 / 5],
        means_p=[1 / 2, 7 / 5],
        covs_p=[3 / 2, 8 / 5],
    )


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(scale):
    # Same as test_predict_then_update in other units:
    # states scale by s, covariances by s**2
    check(
        run_scalar(scale=scale),
        means=[2 / 3, 3 / 2],
        covs=[2 / 3, 5 / 8],
        means_p=[0.0, 2 / 3],
        covs_p=[2.0, 5 / 3],
        scale=scale,
    )


def test_two_dimensional_state():
    means, covs, means_p, covs_p = batch_filter(
        col(0, 1),
        np.eye(2),
        [col(3)],
        [np.array([[1.0, 1.0], [0.0, 1.0]])],
        [np.zeros((2, 2))],
        [np.array([[1.0, 0.0]])],
        [mat(1)],
    )
    assert means.shape == (1, 2, 1)
    assert covs.shape == (1, 2, 2)
    assert means_p.shape == (1, 2, 1)
    assert covs_p.shape == (1, 2, 2)
    # prior x = F x = [0+1, 1] = [1, 1]
    assert_allclose(means_p[0], col(1, 1), rtol=1e-6)
    # prior P = F I F' = [[2, 1], [1, 1]]
    assert_allclose(covs_p[0], [[2, 1], [1, 1]], rtol=1e-6)
    # S=2+1=3; K=[2/3, 1/3]; y=3-1=2; x=[1+4/3, 1+2/3]=[7/3, 5/3]
    assert_allclose(means[0], col(7 / 3, 5 / 3), rtol=1e-6)
    # P=(I-KH)P = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    assert_allclose(covs[0], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]], rtol=1e-6)


def test_matrices_are_taken_per_time_step():
    result = batch_filter(
        col(1),
        mat(1),
        [col(3), col(20)],
        [mat(2), mat(3)],
        [mat(1), mat(2)],
        [mat(1), mat(2)],
        [mat(5), mat(4)],
    )
    # step 0: prior x=2*1=2, P=4*1+1=5; S=10; K=1/2; x=2+1/2*(3-2)=2.5; P=2.5
    # step 1: prior x=3*2.5=7.5, P=9*2.5+2=24.5; S=4*24.5+4=102; K=49/102
    #         x=7.5+49/102*(20-15)=7.5+245/102; P=(1-98/102)*24.5=98/102
    check(
        result,
        means=[2.5, 7.5 + 245 / 102],
        covs=[2.5, 98 / 102],
        means_p=[2.0, 7.5],
        covs_p=[5.0, 24.5],
    )


def test_control_input_and_none_control_means_zero():
    result = batch_filter(
        col(0),
        mat(1),
        [col(8), col(10)],
        [mat(1)] * 2,
        [mat(0)] * 2,
        [mat(1)] * 2,
        [mat(1)] * 2,
        Bs=[mat(2)] * 2,
        us=[col(3), None],
    )
    # step 0: prior x=0+2*3=6, P=1; K=1/2; x=6+1/2*(8-6)=7; P=1/2
    # step 1: u=None -> 0: prior x=7, P=1/2; K=1/3; x=7+1/3*(10-7)=8; P=1/3
    check(
        result,
        means=[7.0, 8.0],
        covs=[1 / 2, 1 / 3],
        means_p=[6.0, 7.0],
        covs_p=[1.0, 1 / 2],
    )


def test_missing_measurement():
    result = batch_filter(
        col(0),
        mat(1),
        [col(1), None],
        [mat(1)] * 2,
        [mat(1)] * 2,
        [mat(1)] * 2,
        [mat(1)] * 2,
    )
    # step 0: x=2/3, P=2/3 (as in test_predict_then_update)
    # step 1: prior x=2/3, P=5/3; no measurement, so posterior = prior
    check(
        result,
        means=[2 / 3, 2 / 3],
        covs=[2 / 3, 5 / 3],
        means_p=[0.0, 2 / 3],
        covs_p=[2.0, 5 / 3],
    )


def test_second_call_with_changed_R_and_same_initial_state():
    x, P = col(0), mat(1)
    zs = [col(1), col(2)]
    ones = [mat(1)] * 2

    batch_filter(x, P, zs, ones, ones, ones, ones)
    result = batch_filter(x, P, zs, ones, ones, ones, [mat(3)] * 2)

    # step 0: P-=2; K=2/5; x=2/5; P=(3/5)*2=6/5
    # step 1: P-=11/5; K=(11/5)/(26/5)=11/26
    #         x=2/5+11/26*(2-2/5)=14/13; P=(15/26)*(11/5)=33/26
    check(
        result,
        means=[2 / 5, 14 / 13],
        covs=[6 / 5, 33 / 26],
        means_p=[0.0, 2 / 5],
        covs_p=[2.0, 11 / 5],
    )


def test_second_call_with_changed_update_first():
    run_scalar(update_first=False)
    # Expected values are derived in test_update_then_predict
    check(
        run_scalar(update_first=True),
        means=[1 / 2, 7 / 5],
        covs=[1 / 2, 3 / 5],
        means_p=[1 / 2, 7 / 5],
        covs_p=[3 / 2, 8 / 5],
    )


def test_saver_called_after_every_epoch():
    class CountingSaver:
        count = 0

        def save(self):
            self.count += 1

    saver = CountingSaver()
    ones = [mat(1)] * 3
    batch_filter(col(0), mat(1), [col(1), col(2), col(3)],
                 ones, ones, ones, ones, saver=saver)
    # 3 measurements -> 3 epochs -> 3 calls
    assert saver.count == 3


# LOOKS WRONG: a None entry in Bs is said to use `self.B`, I would expect a stated default for this standalone function, because it has no `self`.
# LOOKS WRONG: the example calls `kf.batch_filter(zs, ...)` without x or P, I would expect `batch_filter(x, P, zs, Fs, Qs, Hs, Rs)`, because that is the documented signature.
# LOOKS WRONG: the example passes `Qs=None`, I would expect a list of covariances, because Qs is documented as a required list and no meaning is given for None.
# LOOKS WRONG: `means_predictions` and `covariance_predictions` are explained using `means[k,:]` and `covariance[k,:,:]`, I would expect their own names, because those names refer to the post-update outputs.

# NOT SETTLED: output shape for a one-dimensional x of shape (dim_x,), should the means be (n, dim_x) or (n, dim_x, 1)?
