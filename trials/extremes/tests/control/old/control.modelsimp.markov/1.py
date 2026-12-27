import warnings

import numpy as np
import pytest
import control as ct
from control.modelsimp import markov

# True Markov parameters [D, CB, CAB, CA^2B]; all later ones are zero,
# which is the assumption stated for m = 4.
H_TRUE = np.array([0.5, 1.0, -0.4, 0.2])


def fir_output(h, u):
    # y[k] = sum_i h[i] u[k-i], with u[k] = 0 for k < 0 (zero initial state)
    return np.convolve(u, h)[: len(u)]


def random_input(n=30, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def regression_matrix(u, m):
    # row k is [u[k], u[k-1], ..., u[k-m+1]], zero before the start
    return np.array(
        [[u[k - i] if k >= i else 0.0 for i in range(m)] for k in range(len(u))]
    )


def by_lag(H, p, q, m):
    """Return H indexed as [output, input, lag] for distinct p, q, m."""
    H = np.asarray(H)
    if H.shape == (p, q * m):  # block row [D CB CAB ...]
        return H.reshape(p, m, q).transpose(0, 2, 1)
    H = np.squeeze(H)
    sizes = [s for s in (p, q, m) if s != 1]
    assert sorted(H.shape) == sorted(sizes)
    order = [H.shape.index(s) for s in sizes]
    return H.transpose(order).reshape(p, q, m)


def test_recovers_fir_parameters_from_1d_data():
    u = random_input()
    y = fir_output(H_TRUE, u)
    H = markov(y, u, 4)
    # exact data, so H = [D, CB, CAB, CA^2B] = [0.5, 1.0, -0.4, 0.2]
    assert np.size(H) == 4
    np.testing.assert_allclose(np.ravel(H), [0.5, 1.0, -0.4, 0.2], atol=1e-10)


def test_hand_computed_data():
    u = np.array([1.0, 2.0, 0.0, -1.0, 1.0])
    # h = [2, 3]
    # y0 = 2*1          = 2
    # y1 = 2*2  + 3*1   = 7
    # y2 = 2*0  + 3*2   = 6
    # y3 = 2*-1 + 3*0   = -2
    # y4 = 2*1  + 3*-1  = -1
    y = np.array([2.0, 7.0, 6.0, -2.0, -1.0])
    H = markov(y, u, 2)
    np.testing.assert_allclose(np.ravel(H), [2.0, 3.0], atol=1e-10)


def test_m_keyword():
    u = random_input()
    y = fir_output(H_TRUE, u)
    H = markov(y, u, m=4)
    # same as H_TRUE = [0.5, 1.0, -0.4, 0.2]
    np.testing.assert_allclose(np.ravel(H), H_TRUE, atol=1e-10)


def test_extra_parameters_are_zero():
    u = random_input()
    y = fir_output(H_TRUE, u)
    H = markov(y, u, 6)
    # H_TRUE followed by CA^3B = 0 and CA^4B = 0
    np.testing.assert_allclose(
        np.ravel(H), [0.5, 1.0, -0.4, 0.2, 0.0, 0.0], atol=1e-10
    )


def test_default_m_is_length_of_1d_input():
    # u[0] dominates, so the square system is well conditioned
    u = np.array([1.0, 0.3, -0.2, 0.1, 0.05, -0.1, 0.05, 0.02])
    y = fir_output(H_TRUE, u)
    H = markov(y, u)
    # m = len(u) = 8: H_TRUE followed by 8 - 4 = 4 zeros
    assert np.size(H) == 8
    np.testing.assert_allclose(
        np.ravel(H), [0.5, 1.0, -0.4, 0.2, 0, 0, 0, 0], atol=1e-10
    )


@pytest.mark.parametrize("truncate", [False, True])
def test_least_squares_solution_on_noisy_data(truncate):
    m = 4
    u = random_input(40, seed=1)
    noise = np.random.default_rng(2).standard_normal(40)
    y = fir_output(H_TRUE, u) + 0.1 * noise
    # truncate=False uses all equations; truncate=True omits the first m
    start = m if truncate else 0
    expected = np.linalg.lstsq(
        regression_matrix(u, m)[start:], y[start:], rcond=None
    )[0]
    H = markov(y, u, m, truncate=truncate)
    np.testing.assert_allclose(np.ravel(H), expected, atol=1e-9)


def test_truncate_ignores_first_m_equations():
    u = random_input()
    y = fir_output(H_TRUE, u)
    y[:4] += np.array([5.0, -3.0, 2.0, 7.0])  # only the first m = 4 samples
    H = markov(y, u, 4, truncate=True)
    # remaining equations are exact, so H = H_TRUE
    np.testing.assert_allclose(np.ravel(H), H_TRUE, atol=1e-10)


def test_dt_true_does_not_scale():
    u = random_input()
    y = fir_output(H_TRUE, u)
    H = markov(y, u, 4, dt=True)
    # unspecified sampling time: H = H_TRUE
    np.testing.assert_allclose(np.ravel(H), H_TRUE, atol=1e-10)


@pytest.mark.parametrize("dt", [0.5, 2.0])
def test_dt_scales_to_unit_area_impulse_response(dt):
    u = random_input()
    y = fir_output(H_TRUE, u)
    H = markov(y, u, 4, dt=dt)
    # a unit-area impulse has height 1/dt, so its response is H_TRUE / dt
    # dt=0.5: [1.0, 2.0, -0.8, 0.4]; dt=2: [0.25, 0.5, -0.2, 0.1]
    np.testing.assert_allclose(np.ravel(H), H_TRUE / dt, atol=1e-10)


def make_response(dt):
    # FIR system with D = 0.5, CB = 1.0, CAB = -0.4, CA^kB = 0 for k > 1
    sys = ct.ss(
        [[0, 0], [1, 0]], [[1], [0]], [[1.0, -0.4]], [[0.5]], dt
    )
    T = np.arange(30) * dt
    return ct.forced_response(sys, T, random_input())


@pytest.mark.parametrize("dt", [1.0, 0.5])
def test_time_response_data_default_dt_from_time_vector(dt):
    H = markov(make_response(dt), 3)
    # default dt = time[1] - time[0], so H = [0.5, 1.0, -0.4] / dt
    # dt=1: [0.5, 1.0, -0.4]; dt=0.5: [1.0, 2.0, -0.8]
    np.testing.assert_allclose(
        np.ravel(H), np.array([0.5, 1.0, -0.4]) / dt, atol=1e-10
    )


def test_time_response_data_ignores_transpose():
    H = markov(make_response(1.0), 3, transpose=True)
    # transpose is ignored: H = [0.5, 1.0, -0.4]
    np.testing.assert_allclose(np.ravel(H), [0.5, 1.0, -0.4], atol=1e-10)


def mimo_data():
    # p = 2 outputs, q = 3 inputs, m = 4 lags; h[output, input, lag]
    h = np.random.default_rng(3).standard_normal((2, 3, 4))
    U = np.random.default_rng(4).standard_normal((3, 50))
    Y = np.array(
        [sum(fir_output(h[i, j], U[j]) for j in range(3)) for i in range(2)]
    )
    return h, Y, U


def test_mimo_recovery():
    h, Y, U = mimo_data()
    H = markov(Y, U, 4)
    np.testing.assert_allclose(by_lag(H, 2, 3, 4), h, atol=1e-9)


def test_mimo_transposed_data():
    h, Y, U = mimo_data()
    H = np.asarray(markov(Y.T, U.T, 4, transpose=True))
    # same system with rows as time points; accept the result or its transpose
    if H.shape == (3 * 4, 2):
        H = H.T
    np.testing.assert_allclose(by_lag(H, 2, 3, 4), h, atol=1e-9)


def test_warns_when_data_shorter_than_m():
    u = np.array([1.0, 0.5, -0.5])
    y = fir_output(H_TRUE, u)
    # 3 samples < m = 5 requested parameters: ill-posed
    with pytest.warns(Warning):
        markov(y, u, 5)

# LOOKS WRONG: `m` "Defaults to len(U)", I would expect the number of time samples, because for 2D `U` with `transpose=False`, len(U) is the number of inputs.
# LOOKS WRONG: "`YY` is a 1D or 3D array, and r is an integer", I would expect `Y` and `U` as 1D or 2D arrays and `m` as the integer, because the parameter list says so and defines no `YY` or `r`.
# LOOKS WRONG: reference [1] is dated 2012, I would expect 1993, because Journal of Guidance, Control, and Dynamics volume 16, issue 2 was published in 1993.

# NOT SETTLED: the shape of `H` for multiple inputs or outputs (and whether `transpose=True` changes it), so should it be (outputs, inputs, m), a block row (outputs, inputs*m), or something else?
