import numpy as np
import pytest
from numpy.testing import assert_allclose

from filterpy.kalman.kalman_filter import batch_filter


def m(v):
    return np.array([[v]], dtype=float)


def run_1d(zs, x0=0.0, P0=1.0, F=1.0, Q=1.0, H=1.0, R=2.0, **kwargs):
    n = len(zs)
    return batch_filter(
        m(x0), m(P0), [None if z is None else m(z) for z in zs],
        [m(F)] * n, [m(Q)] * n, [m(H)] * n, [m(R)] * n, **kwargs)


def check(result, means, covs, means_p, covs_p):
    n = len(means)
    assert len(result) == 4
    for got, expected in zip(result, (means, covs, means_p, covs_p)):
        assert np.shape(got) == (n, 1, 1)
        assert_allclose(np.ravel(got), expected, rtol=1e-9)


def test_predict_then_update():
    check(
        run_1d([1, 2]),
        # K=2/(2+2)=.5: 0+.5*(1-0)=.5; .5+.5*(2-.5)=1.25
        [0.5, 1.25],
        # (1-.5)*2=1 at both steps
        [1, 1],
        # F*x: 0; .5
        [0, 0.5],
        # P+Q: 1+1=2; 1+1=2
        [2, 2])


def test_update_first():
    check(
        run_1d([1, 2], update_first=True),
        # K=1/3: x=1/3; K=(5/3)/(5/3+2)=5/11: 1/3+5/11*(2-1/3)=12/11
        [1 / 3, 12 / 11],
        # (1-1/3)*1=2/3; (1-5/11)*5/3=10/11
        [2 / 3, 10 / 11],
        # F=1, so predicted x equals updated x
        [1 / 3, 12 / 11],
        # 2/3+1=5/3; 10/11+1=21/11
        [5 / 3, 21 / 11])


def test_missing_measurement_skips_update():
    check(
        run_1d([1, None, 2]),
        # .5; no update, .5; K=3/5: .5+.6*(2-.5)=1.4
        [0.5, 0.5, 1.4],
        # 1; no update, 1+1=2; (1-.6)*3=1.2
        [1, 2, 1.2],
        # 0; .5; .5
        [0, 0.5, 0.5],
        # 1+1=2; 1+1=2; 2+1=3
        [2, 2, 3])


def test_control_input_and_none_u_is_zero():
    check(
        run_1d([10, 10], x0=1, Bs=[m(2), m(2)], us=[m(3), None]),
        # 7+.5*(10-7)=8.5; 8.5+.5*(10-8.5)=9.25
        [8.5, 9.25],
        # .5*2=1 at both steps
        [1, 1],
        # 1+2*3=7; 8.5+2*0=8.5
        [7, 8.5],
        # 1+1=2 at both steps
        [2, 2])


def test_time_varying_matrices():
    result = batch_filter(
        m(1), m(1), [m(4), m(20)],
        [m(2), m(3)], [m(1), m(0.5)], [m(1), m(2)], [m(5), m(4)])
    check(
        result,
        # 2+.5*(4-2)=3; K=23*2/(4*23+4)=23/48: 9+23/48*(20-18)=239/24
        [3, 239 / 24],
        # .5*5=2.5; (1-2*23/48)*23=23/24
        [2.5, 23 / 24],
        # 2*1=2; 3*3=9
        [2, 9],
        # 4*1+1=5; 9*2.5+.5=23
        [5, 23])


def test_two_dimensional_state():
    means, covs, means_p, covs_p = batch_filter(
        np.array([[0.0], [1.0]]), np.eye(2), [m(2)],
        [np.array([[1.0, 1.0], [0.0, 1.0]])], [np.zeros((2, 2))],
        [np.array([[1.0, 0.0]])], [m(1)])
    assert means.shape == (1, 2, 1)
    assert covs.shape == (1, 2, 2)
    assert means_p.shape == (1, 2, 1)
    assert covs_p.shape == (1, 2, 2)
    # F*x = [0+1, 1]
    assert_allclose(means_p[0], [[1], [1]], rtol=1e-9)
    # F*I*F' = [[2,1],[1,1]]
    assert_allclose(covs_p[0], [[2, 1], [1, 1]], rtol=1e-9)
    # S=3, K=[2/3,1/3], y=1: [1+2/3, 1+1/3]
    assert_allclose(means[0], [[5 / 3], [4 / 3]], rtol=1e-9)
    # Pp-K*[2,1] = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    assert_allclose(covs[0], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]], rtol=1e-9)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_change_of_units(s):
    result = run_1d([s, 2 * s], P0=s**2, Q=s**2, R=2 * s**2)
    check(
        result,
        # ordinary result [.5, 1.25] times s
        [0.5 * s, 1.25 * s],
        # ordinary result [1, 1] times s^2
        [s**2, s**2],
        # [0, .5] times s
        [0, 0.5 * s],
        # [2, 2] times s^2
        [2 * s**2, 2 * s**2])


def test_second_call_with_changed_R():
    x, P = m(0), m(1)
    zs, Fs, Qs, Hs = [m(1)], [m(1)], [m(1)], [m(1)]
    first = batch_filter(x, P, zs, Fs, Qs, Hs, [m(2)])
    # K=2/(2+2)=.5: x=.5, P=1
    check(first, [0.5], [1], [0], [2])
    second = batch_filter(x, P, zs, Fs, Qs, Hs, [m(6)])
    # K=2/(2+6)=.25: x=.25, P=.75*2=1.5
    check(second, [0.25], [1.5], [0], [2])


def test_second_call_with_changed_order():
    x, P = m(0), m(1)
    args = ([m(1)], [m(1)], [m(1)], [m(1)], [m(2)])
    batch_filter(x, P, *args)
    second = batch_filter(x, P, *args, update_first=True)
    # K=1/(1+2)=1/3: x=1/3, P=2/3, then predicted P=2/3+1=5/3
    check(second, [1 / 3], [2 / 3], [1 / 3], [5 / 3])


def test_saver_called_every_epoch():
    class CountingSaver:
        calls = 0

        def save(self):
            self.calls += 1

    saver = CountingSaver()
    run_1d([1, None, 2], saver=saver)
    # one call for each of the 3 epochs, including the missing one
    assert saver.calls == 3


# LOOKS WRONG: a None entry in Bs is said to use `self.B`, I would expect a stated default (such as no control effect), because this is a function with no `self`.
# LOOKS WRONG: the example calls `kf.batch_filter(zs, ...)` without x or P, I would expect `batch_filter(x, P, zs, Fs, Qs, Hs, Rs, ...)`, because the signature requires them.
# LOOKS WRONG: the example passes `Qs=None`, I would expect a list of Q matrices, because Qs is a required list with no documented None behaviour.
# LOOKS WRONG: `means_predictions` and `covariance_predictions` are explained using `means[k,:]` and `covariance[k,:,:]`, I would expect their own names, because those refer to the post-update outputs.
# NOT SETTLED: the control matrix when `us` is given but `Bs` or one of its entries is None; should it be zero, identity or something else?
