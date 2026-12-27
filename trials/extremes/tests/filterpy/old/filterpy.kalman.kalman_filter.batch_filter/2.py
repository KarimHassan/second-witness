import numpy as np
import pytest

from filterpy.kalman.kalman_filter import batch_filter


def m(value):
    """Return a 1x1 float matrix."""
    return np.array([[float(value)]])


def check(actual, expected):
    """Compare a sequence of 1x1 results against a list of scalars."""
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float).reshape(-1), expected, rtol=1e-10, atol=1e-12
    )


def run_scalar(zs, update_first=False, **kwargs):
    n = len(zs)
    return batch_filter(
        m(0), m(1), zs,
        Fs=[m(2)] * n, Qs=[m(1)] * n, Hs=[m(1)] * n, Rs=[m(1)] * n,
        update_first=update_first, **kwargs
    )


def test_predict_then_update_is_default():
    means, covs, means_p, covs_p = run_scalar([m(3), m(10)])

    # k=0: x- = 2*0 = 0; k=1: x- = 2*2.5 = 5
    check(means_p, [0, 5])
    # k=0: P- = 2*1*2+1 = 5; k=1: P- = 4*(5/6)+1 = 13/3
    check(covs_p, [5, 13 / 3])
    # k=0: K=5/6, x = 0+(5/6)*3 = 2.5; k=1: K=13/16, x = 5+(13/16)*(10-5) = 145/16
    check(means, [2.5, 145 / 16])
    # k=0: P = (1-5/6)*5 = 5/6; k=1: P = (1-13/16)*13/3 = 13/16
    check(covs, [5 / 6, 13 / 16])


def test_update_then_predict_when_update_first():
    means, covs, means_p, covs_p = run_scalar([m(3), m(10)], update_first=True)

    # k=0: K=1/2, x = 0+0.5*3 = 1.5; k=1: K=3/4, x = 3+0.75*(10-3) = 8.25
    check(means, [1.5, 8.25])
    # k=0: P = 0.5*1 = 0.5; k=1: P = 0.25*3 = 0.75
    check(covs, [0.5, 0.75])
    # x- = 2*1.5 = 3; 2*8.25 = 16.5
    check(means_p, [3, 16.5])
    # P- = 4*0.5+1 = 3; 4*0.75+1 = 4
    check(covs_p, [3, 4])


def test_missing_measurement_skips_update():
    means, covs, means_p, covs_p = run_scalar([None, m(3)])

    # k=0: x- = 0; k=1: x- = 2*0 = 0
    check(means_p, [0, 0])
    # k=0: P- = 4*1+1 = 5; k=1: P- = 4*5+1 = 21
    check(covs_p, [5, 21])
    # k=0: no measurement, x = x- = 0; k=1: K=21/22, x = (21/22)*3 = 63/22
    check(means, [0, 63 / 22])
    # k=0: P = P- = 5; k=1: P = (1/22)*21 = 21/22
    check(covs, [5, 21 / 22])


def test_missing_measurement_with_update_first():
    means, covs, means_p, covs_p = run_scalar([None, m(3)], update_first=True)

    # k=0: no update, x=0, P=1; predict x-=0, P-=5
    # k=1: K=5/6, x = (5/6)*3 = 2.5, P = 5/6
    check(means, [0, 2.5])
    check(covs, [1, 5 / 6])
    # x- = 2*0 = 0; 2*2.5 = 5
    check(means_p, [0, 5])
    # P- = 4*1+1 = 5; 4*(5/6)+1 = 13/3
    check(covs_p, [5, 13 / 3])


def test_uses_the_matrices_of_each_time_step():
    means, covs, means_p, covs_p = batch_filter(
        m(1), m(1), [m(2), m(8)],
        Fs=[m(1), m(2)], Qs=[m(0), m(3)], Hs=[m(1), m(2)], Rs=[m(1), m(4)]
    )

    # k=0: x- = 1*1 = 1; k=1: x- = 2*1.5 = 3
    check(means_p, [1, 3])
    # k=0: P- = 1+0 = 1; k=1: P- = 4*0.5+3 = 5
    check(covs_p, [1, 5])
    # k=0: K=1/2, x = 1+0.5*(2-1) = 1.5
    # k=1: S = 4*5+4 = 24, K = 10/24 = 5/12, x = 3+(5/12)*(8-6) = 23/6
    check(means, [1.5, 23 / 6])
    # k=0: P = 0.5; k=1: P = (1-(5/12)*2)*5 = 5/6
    check(covs, [0.5, 5 / 6])


def test_control_input_enters_prediction():
    means, covs, means_p, covs_p = batch_filter(
        m(1), m(1), [None, None],
        Fs=[m(1)] * 2, Qs=[m(0)] * 2, Hs=[m(1)] * 2, Rs=[m(1)] * 2,
        Bs=[m(2), m(5)], us=[m(3), m(4)]
    )

    # k=0: 1*1+2*3 = 7; k=1: 1*7+5*4 = 27
    check(means_p, [7, 27])
    check(means, [7, 27])
    # F=1, Q=0: P stays 1
    check(covs_p, [1, 1])
    check(covs, [1, 1])


def test_none_control_input_means_zero():
    means, _, means_p, _ = batch_filter(
        m(1), m(1), [None, None],
        Fs=[m(1)] * 2, Qs=[m(0)] * 2, Hs=[m(1)] * 2, Rs=[m(1)] * 2,
        Bs=[m(2), m(2)], us=[m(3), None]
    )

    # k=0: 1+2*3 = 7; k=1: 7+2*0 = 7
    check(means_p, [7, 7])
    check(means, [7, 7])


@pytest.mark.parametrize("update_first", [False, True])
def test_output_shapes(update_first):
    n = 3
    results = batch_filter(
        np.zeros((2, 1)), np.eye(2), [m(1), None, m(2)],
        Fs=[np.eye(2)] * n, Qs=[np.eye(2)] * n,
        Hs=[np.array([[1.0, 0.0]])] * n, Rs=[m(1)] * n,
        update_first=update_first
    )
    means, covs, means_p, covs_p = results

    assert np.asarray(means).shape == (n, 2, 1)
    assert np.asarray(covs).shape == (n, 2, 2)
    assert np.asarray(means_p).shape == (n, 2, 1)
    assert np.asarray(covs_p).shape == (n, 2, 2)


def test_two_state_step():
    means, covs, means_p, covs_p = batch_filter(
        np.array([[0.0], [1.0]]), np.eye(2), [m(4)],
        Fs=[np.array([[1.0, 1.0], [0.0, 1.0]])], Qs=[np.zeros((2, 2))],
        Hs=[np.array([[1.0, 0.0]])], Rs=[m(1)]
    )

    # x- = [0+1, 1] = [1, 1]
    np.testing.assert_allclose(means_p[0], [[1], [1]])
    # P- = F*I*F' = [[2, 1], [1, 1]]
    np.testing.assert_allclose(covs_p[0], [[2, 1], [1, 1]])
    # S=3, K=[2/3, 1/3], y=4-1=3, x = [1+2, 1+1]
    np.testing.assert_allclose(means[0], [[3], [2]])
    # P = P- - K*S*K' = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    np.testing.assert_allclose(covs[0], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]])


@pytest.mark.parametrize("update_first", [False, True])
def test_saver_called_after_every_epoch(update_first):
    class CountingSaver:
        calls = 0

        def save(self):
            self.calls += 1

    saver = CountingSaver()
    run_scalar([m(1), None, m(2)], update_first=update_first, saver=saver)

    # one call per epoch, 3 epochs
    assert saver.calls == 3


# LOOKS WRONG: a None entry in Bs makes the filter use `self.B`, I would expect a stated default such as no control effect, because this function has no `self`.
# LOOKS WRONG: the example calls `kf.batch_filter(zs, ...)` without x or P, I would expect `batch_filter(x, P, zs, ...)`, because the documented signature is a function that requires both.
# LOOKS WRONG: the example passes `Qs=None` and omits Qs values, I would expect a list of matrices, because Qs has no default and is not documented as accepting None.
# LOOKS WRONG: the means_predictions and covariance_predictions entries describe `means[k,:]` and `covariance[k,:,:]`, I would expect the `_predictions` names, because those two names refer to the post-update results.

# NOT SETTLED: us may be supplied while Bs is left as None, so should the control input then be ignored, added directly (B = I), or rejected?
