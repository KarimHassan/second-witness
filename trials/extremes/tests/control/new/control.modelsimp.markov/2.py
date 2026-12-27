import warnings

import numpy as np
import pytest

import control as ct
from control.modelsimp import markov

# FIR system used below: A = [[0, 1], [0, 0]], B = [0, 1]^T, C = [-1, 3], D = 2
# D = 2, CB = -1*0 + 3*1 = 3, AB = [1, 0]^T, CAB = -1*1 + 3*0 = -1, CA^2B = 0
H_TRUE = np.array([2.0, 3.0, -1.0])
U = np.array([1.0, -0.5, 2.0, 0.3, -1.2, 0.7, 1.5, -0.8, 0.2, 1.1])


def simulate(h, u):
    """Zero initial state: y[k] = sum_i h[i] u[k-i]."""
    return np.convolve(u, h)[:len(u)]


def check(got, expected, rtol=1e-6):
    got = np.squeeze(np.asarray(got))
    expected = np.squeeze(np.asarray(expected))
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def test_siso_positional_m():
    # expected [D, CB, CAB] = [2, 3, -1]
    check(markov(simulate(H_TRUE, U), U, 3), [2.0, 3.0, -1.0])


def test_siso_keyword_m():
    # expected [D, CB, CAB] = [2, 3, -1]
    check(markov(simulate(H_TRUE, U), U, m=3), [2.0, 3.0, -1.0])


def test_siso_2d_row_arrays():
    Y = simulate(H_TRUE, U)
    # columns are time points; expected [2, 3, -1]
    check(markov(Y[np.newaxis, :], U[np.newaxis, :], 3), [2.0, 3.0, -1.0])


def test_siso_transpose():
    Y = simulate(H_TRUE, U)
    # rows are time points; expected [2, 3, -1]
    got = markov(Y[:, np.newaxis], U[:, np.newaxis], 3, transpose=True)
    check(got, [2.0, 3.0, -1.0])


def test_single_input_two_outputs():
    Y = np.vstack([simulate(H_TRUE, U), simulate([1.0, -4.0, 0.5], U)])
    # one row per output: [2, 3, -1] and [1, -4, 0.5]
    got = markov(Y, U[np.newaxis, :], 3)
    check(got, [[2.0, 3.0, -1.0], [1.0, -4.0, 0.5]])


def test_default_m_is_len_u():
    u = np.array([2.0, 1.0, 0.0, 0.0, 0.0])
    # y[0] = 2*1 = 2
    # y[1] = 2*2 + 1*1 = 5
    # y[2] = 2*3 + 1*2 = 8
    # y[3] = 2*4 + 1*3 = 11
    # y[4] = 2*5 + 1*4 = 14
    y = np.array([2.0, 5.0, 8.0, 11.0, 14.0])
    # five equations, five unknowns: H = [1, 2, 3, 4, 5]
    check(markov(y, u), [1.0, 2.0, 3.0, 4.0, 5.0])


def test_least_squares_uses_all_equations():
    u = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 5.0, 5.0])
    # H0 = (1*2 + 2*5 + 3*5) / (1 + 4 + 9) = 27/14
    check(markov(y, u, 1), [27.0 / 14.0])


def test_truncate_drops_first_m_equations():
    u = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 5.0, 5.0])
    # drop the first equation: H0 = (2*5 + 3*5) / (4 + 9) = 25/13
    check(markov(y, u, 1, truncate=True), [25.0 / 13.0])


def test_truncate_ignores_initial_transient():
    Y = simulate(H_TRUE, U)
    Y[0] += 5.0  # effect of a nonzero initial state
    Y[1] -= 2.0
    # remaining equations are exact: [2, 3, -1]
    check(markov(Y, U, 3, truncate=True), [2.0, 3.0, -1.0])


def test_dt_true_does_not_scale():
    # unspecified sampling time: [2, 3, -1]
    check(markov(simulate(H_TRUE, U), U, 3, dt=True), [2.0, 3.0, -1.0])


def test_dt_float_scales_to_unit_area_impulse():
    # unit-area impulse has height 1/dt: [2, 3, -1] / 0.5 = [4, 6, -2]
    check(markov(simulate(H_TRUE, U), U, 3, dt=0.5), [4.0, 6.0, -2.0])


def test_time_response_data_default_dt():
    t = 0.5 * np.arange(len(U))
    data = ct.TimeResponseData(time=t, outputs=simulate(H_TRUE, U), inputs=U)
    # dt = t[1] - t[0] = 0.5: [2, 3, -1] / 0.5 = [4, 6, -2]
    check(markov(data, 3), [4.0, 6.0, -2.0])


def test_time_response_data_keyword_m():
    t = 0.25 * np.arange(len(U))
    data = ct.TimeResponseData(time=t, outputs=simulate(H_TRUE, U), inputs=U)
    # [2, 3, -1] / 0.25 = [8, 12, -4]
    check(markov(data, m=3), [8.0, 12.0, -4.0])


def test_very_small_result_from_small_output():
    Y = simulate(H_TRUE, U) * 1e-12
    # [2, 3, -1] * 1e-12
    check(markov(Y, U, 3), [2e-12, 3e-12, -1e-12])


def test_very_large_result_from_large_output():
    Y = simulate(H_TRUE, U) * 1e12
    # [2, 3, -1] * 1e12
    check(markov(Y, U, 3), [2e12, 3e12, -1e12])


def test_very_small_result_from_large_input():
    Y = simulate(H_TRUE, U)
    # H = y/u: [2, 3, -1] / 1e12
    check(markov(Y, U * 1e12, 3), [2e-12, 3e-12, -1e-12])


def test_very_large_result_from_small_input():
    Y = simulate(H_TRUE, U)
    # H = y/u: [2, 3, -1] / 1e-12
    check(markov(Y, U * 1e-12, 3), [2e12, 3e12, -1e12])


def test_very_small_sampling_time():
    # [2, 3, -1] / 1e-12 = [2e12, 3e12, -1e12]
    check(markov(simulate(H_TRUE, U), U, 3, dt=1e-12), [2e12, 3e12, -1e12])


def test_very_large_sampling_time():
    # [2, 3, -1] / 1e12 = [2e-12, 3e-12, -1e-12]
    check(markov(simulate(H_TRUE, U), U, 3, dt=1e12), [2e-12, 3e-12, -1e-12])


def test_second_call_with_new_output():
    Y = simulate(H_TRUE, U)
    check(markov(Y, U, 3), [2.0, 3.0, -1.0])
    Y[:] = simulate([1.0, -4.0, 0.5], U)  # same array object, new contents
    check(markov(Y, U, 3), [1.0, -4.0, 0.5])


def test_second_call_with_new_dt():
    Y = simulate(H_TRUE, U)
    check(markov(Y, U, 3, dt=0.5), [4.0, 6.0, -2.0])  # H / 0.5
    check(markov(Y, U, 3, dt=2.0), [1.0, 1.5, -0.5])  # H / 2


def test_second_call_with_new_m():
    u = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 7.0, 12.0])
    # H = [2, 3]: y = [2*1, 2*2 + 3*1, 2*3 + 3*2] = [2, 7, 12]
    check(markov(y, u, 2), [2.0, 3.0])
    # m = 1: H0 = (1*2 + 2*7 + 3*12) / 14 = 52/14
    check(markov(y, u, 1), [52.0 / 14.0])


def test_inputs_not_modified():
    Y = simulate(H_TRUE, U)
    u = U.copy()
    Y_before = Y.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        markov(Y, u, 3, dt=0.5)
    np.testing.assert_array_equal(Y, Y_before)
    np.testing.assert_array_equal(u, U)


def test_warns_when_not_enough_data():
    u = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 7.0, 12.0])
    # 5 parameters requested from 3 samples
    with pytest.warns(Warning):
        markov(y, u, 5)


# LOOKS WRONG: "m ... Defaults to len(U)", expected the number of time points, because len(U) of a 2D (inputs, time) array is the number of inputs.
# LOOKS WRONG: "`YY` is a 1D or 3D array, and r is an integer", expected Y and U as 1D or 2D arrays and m as the integer, because no YY or r exists and the data must be 1D or 2D.
# LOOKS WRONG: reference [1] is dated 2012, expected 1993, because Journal of Guidance, Control, and Dynamics volume 16, issue 2 was published in 1993.

# NOT SETTLED: with several inputs or outputs, is H shaped (outputs, inputs, m) or stacked as [D CB CAB ...], and how does transpose=True arrange it?
