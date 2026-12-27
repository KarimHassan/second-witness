import warnings

import numpy as np
import pytest

import control as ct
from control.modelsimp import markov


# FIR system used for SISO tests: H = [D, CB, CAB, CA^2B]
H_TRUE = np.array([1.0, 2.0, 0.5, -1.0])


def _fir_output(h, u):
    """y[k] = sum_i h[i] u[k-i], with u[k] = 0 for k < 0."""
    return np.convolve(u, h)[: len(u)]


def _regressor(u, m):
    """Column i holds u delayed by i samples, zero before the start."""
    phi = np.zeros((len(u), m))
    for i in range(m):
        phi[i:, i] = u[: len(u) - i]
    return phi


def _siso(H, m):
    H = np.asarray(H)
    assert H.size == m
    return H.ravel()


def _to_pqm(H, p, q, m):
    """Reorder axes to (outputs, inputs, lags). p, q, m must be distinct."""
    H = np.asarray(H)
    assert sorted(H.shape) == sorted((p, q, m))
    return H.transpose([H.shape.index(n) for n in (p, q, m)])


def _input(n=40, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def _nilpotent_data(dt):
    # A = [[0,1],[0,0]], B = [0,1]', C = [0.5, 2], D = 1
    # D = 1, CB = 2, CAB = 0.5, CA^2B = 0 (A^2 = 0)
    sys = ct.ss([[0, 1], [0, 0]], [[0], [1]], [[0.5, 2]], [[1]], dt)
    step = 1.0 if dt is True else dt
    T = np.arange(30) * step
    return ct.forced_response(sys, T, _input(30, seed=3))


def test_siso_1d_recovers_fir_parameters():
    u = _input()
    y = _fir_output(H_TRUE, u)
    # exact data, so H = [D, CB, CAB, CA^2B] = [1, 2, 0.5, -1]
    np.testing.assert_allclose(_siso(markov(y, u, 4), 4), H_TRUE, atol=1e-9)


def test_m_keyword_matches_positional():
    u = _input()
    y = _fir_output(H_TRUE, u)
    # same H_TRUE = [1, 2, 0.5, -1]
    np.testing.assert_allclose(_siso(markov(y, u, m=4), 4), H_TRUE, atol=1e-9)


def test_extra_parameters_are_zero():
    u = _input()
    y = _fir_output(H_TRUE, u)
    # CA^kB = 0 past the FIR length: [1, 2, 0.5, -1, 0, 0]
    expected = [1.0, 2.0, 0.5, -1.0, 0.0, 0.0]
    np.testing.assert_allclose(_siso(markov(y, u, 6), 6), expected, atol=1e-9)


def test_hand_computed_small_case():
    u = np.array([1.0, 1.0, 0.0, 0.0])
    # h = [3, 2]: y0 = 3*1 = 3, y1 = 3*1 + 2*1 = 5, y2 = 2*1 = 2, y3 = 0
    y = np.array([3.0, 5.0, 2.0, 0.0])
    np.testing.assert_allclose(_siso(markov(y, u, 2), 2), [3.0, 2.0], atol=1e-10)


def test_default_m_is_length_of_u():
    u = np.array([1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    h = np.array([1.0, 2.0, 0.5, -1.0, 0.0, 0.0])
    y = _fir_output(h, u)
    # m = len(U) = 6; square triangular system with unit diagonal
    np.testing.assert_allclose(_siso(markov(y, u), 6), h, atol=1e-9)


def test_noisy_data_gives_least_squares_solution():
    u = _input(50, seed=1)
    y = _fir_output(H_TRUE, u) + 0.1 * _input(50, seed=2)
    # argmin ||y - Phi h||, all 50 equations
    expected = np.linalg.lstsq(_regressor(u, 4), y, rcond=None)[0]
    np.testing.assert_allclose(_siso(markov(y, u, 4), 4), expected, atol=1e-8)


def test_truncate_uses_only_later_equations():
    u = _input(50, seed=1)
    y = _fir_output(H_TRUE, u) + 0.1 * _input(50, seed=2)
    # argmin over equations k = 4..49 (first m = 4 dropped)
    expected = np.linalg.lstsq(_regressor(u, 4)[4:], y[4:], rcond=None)[0]
    result = markov(y, u, 4, truncate=True)
    np.testing.assert_allclose(_siso(result, 4), expected, atol=1e-8)


def test_truncate_ignores_first_m_outputs():
    u = _input()
    y = _fir_output(H_TRUE, u)
    y[:4] += 100.0  # only equations 0..3 are corrupted
    result = markov(y, u, 4, truncate=True)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE, atol=1e-8)


def test_truncate_handles_unknown_earlier_inputs():
    u = _input(60, seed=4)
    y = _fir_output(H_TRUE, u)
    # window from k = 10: equations from the 5th sample on involve only
    # inputs inside the window, so H = [1, 2, 0.5, -1]
    result = markov(y[10:], u[10:], 4, truncate=True)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE, atol=1e-8)


def test_2d_single_channel_input():
    u = _input()
    y = _fir_output(H_TRUE, u)
    result = markov(y[np.newaxis, :], u[np.newaxis, :], 4)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE, atol=1e-9)


def test_transpose_single_channel():
    u = _input()
    y = _fir_output(H_TRUE, u)
    result = markov(y[:, np.newaxis], u[:, np.newaxis], 4, transpose=True)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE, atol=1e-9)


@pytest.mark.parametrize("transpose", [False, True])
def test_mimo_recovers_each_channel(transpose):
    p, q, m, n = 2, 3, 4, 60
    rng = np.random.default_rng(5)
    H = rng.standard_normal((p, q, m))
    U = rng.standard_normal((q, n))
    # y_a = sum over inputs b of (H[a, b] convolved with u_b)
    Y = np.array([sum(_fir_output(H[a, b], U[b]) for b in range(q))
                  for a in range(p)])
    if transpose:
        result = markov(Y.T, U.T, m, transpose=True)
    else:
        result = markov(Y, U, m)
    np.testing.assert_allclose(_to_pqm(result, p, q, m), H, atol=1e-8)


@pytest.mark.parametrize("dt", [0.5, 2.0])
def test_dt_scales_to_unit_area_impulse_response(dt):
    u = _input()
    y = _fir_output(H_TRUE, u)
    # unit-area pulse has height 1/dt, so the response is H_TRUE / dt:
    # dt=0.5 -> [2, 4, 1, -2]; dt=2 -> [0.5, 1, 0.25, -0.5]
    result = markov(y, u, 4, dt=dt)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE / dt, atol=1e-9)


def test_dt_true_does_not_scale():
    u = _input()
    y = _fir_output(H_TRUE, u)
    result = markov(y, u, 4, dt=True)
    np.testing.assert_allclose(_siso(result, 4), H_TRUE, atol=1e-9)


def test_time_response_data_uses_data_time_step():
    data = _nilpotent_data(0.5)
    # [D, CB, CAB, CA^2B] / 0.5 = [1, 2, 0.5, 0] / 0.5 = [2, 4, 1, 0]
    result = markov(data, 4)
    np.testing.assert_allclose(_siso(result, 4), [2, 4, 1, 0], atol=1e-8)


def test_time_response_data_m_keyword_and_unit_step():
    data = _nilpotent_data(True)
    # time step is 1, so [1, 2, 0.5, 0] / 1
    result = markov(data, m=4)
    np.testing.assert_allclose(_siso(result, 4), [1, 2, 0.5, 0], atol=1e-8)


def test_time_response_data_ignores_transpose():
    data = _nilpotent_data(0.5)
    # [1, 2, 0.5, 0] / 0.5 = [2, 4, 1, 0]
    result = markov(data, 4, transpose=True)
    np.testing.assert_allclose(_siso(result, 4), [2, 4, 1, 0], atol=1e-8)


def test_warns_when_data_shorter_than_m():
    u = np.array([1.0, 0.5, 0.25])
    y = np.array([1.0, 2.0, 3.0])
    # 3 samples < 5 requested parameters
    with pytest.warns(Warning):
        markov(y, u, 5)


def test_documented_example_returns_three_parameters():
    T = np.linspace(0, 10, 100)
    U = np.ones((1, 100))
    T, Y = ct.forced_response(ct.tf([1], [1, 0.5], True), T, U)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = ct.markov(Y, U, 3, transpose=False)
    assert np.asarray(H).size == 3


# LOOKS WRONG: "m ... Defaults to len(U)", I would expect the number of time samples, because for 2D U with transpose=False len(U) is the number of inputs.
# LOOKS WRONG: the example estimates 3 parameters of 1/(z+0.5), I would expect an FIR system or a caveat, because its CA^kB never vanishes as the stated assumption requires.
# LOOKS WRONG: reference [1] is dated 2012, I would expect 1993, because J. Guidance, Control, and Dynamics 16(2), 320-329 is a 1993 issue.
# LOOKS WRONG: "`YY` is a 1D or 3D array, and r is an integer", I would expect Y and U as 1D or 2D arrays and m as the integer, because the parameter list says so and has no YY or r.

# NOT SETTLED: the shape of H is not given for single or multiple channels; what is the axis order for MIMO data, and are singleton input and output axes dropped?
