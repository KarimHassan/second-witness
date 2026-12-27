import warnings

import numpy as np
import pytest

import control as ct
from control.modelsimp import markov

# Exciting input used by most tests (10 samples).
U = np.array([1.0, -1.0, 2.0, 0.5, -0.5, 1.5, -2.0, 1.0, 0.25, -1.25])
# True parameters [D, CB, CAB]; all later terms are zero, as markov assumes.
H = np.array([2.0, -3.0, 0.5])


def simulate(u, h=H):
    # y[k] = sum_i h[i] * u[k-i], with zero initial state
    return np.convolve(u, h)[:len(u)]


def check(got, expected):
    np.testing.assert_allclose(
        np.squeeze(got), expected, rtol=1e-6, atol=0)


def make_data(dt):
    # G(z) = (2 z^2 - 3 z + 0.5) / z^2 = 2 - 3 z^-1 + 0.5 z^-2
    sys = ct.tf([2.0, -3.0, 0.5], [1.0, 0.0, 0.0], dt)
    T = np.arange(len(U)) * dt
    return ct.forced_response(sys, T, U)


def test_recovers_fir_parameters():
    # expected [D, CB, CAB] = [2, -3, 0.5]
    check(markov(simulate(U), U, 3), [2.0, -3.0, 0.5])


def test_m_as_keyword():
    # same data, expected [2, -3, 0.5]
    check(markov(simulate(U), U, m=3), [2.0, -3.0, 0.5])


def test_2d_row_arrays():
    Y = simulate(U).reshape(1, -1)
    # columns are time points; expected [2, -3, 0.5]
    check(markov(Y, U.reshape(1, -1), 3), [2.0, -3.0, 0.5])


def test_transposed_arrays():
    Y = simulate(U).reshape(-1, 1)
    # rows are time points; expected [2, -3, 0.5]
    check(markov(Y, U.reshape(-1, 1), 3, transpose=True), [2.0, -3.0, 0.5])


def test_default_m_is_length_of_1d_input():
    u = np.array([1.0, 0.5, -0.25, 0.75])
    # for h = [2, -3, 0.5, 1]:
    # y0 = 2*1 = 2
    # y1 = 2*0.5 - 3*1 = -2
    # y2 = 2*(-0.25) - 3*0.5 + 0.5*1 = -1.5
    # y3 = 2*0.75 - 3*(-0.25) + 0.5*0.5 + 1*1 = 3.5
    y = np.array([2.0, -2.0, -1.5, 3.5])
    got = markov(y, u)
    assert np.size(got) == 4  # len(U)
    check(got, [2.0, -3.0, 0.5, 1.0])


def test_overdetermined_data_is_solved_by_least_squares():
    u = np.array([1.0, 2.0, 1.0])
    y = np.array([1.0, 5.0, 3.0])
    # h = sum(u*y) / sum(u*u) = (1 + 10 + 3) / (1 + 4 + 1) = 14/6
    check(markov(y, u, 1), 14.0 / 6.0)


def test_truncate_ignores_first_m_equations():
    y = simulate(U)
    y[:3] += np.array([10.0, -7.0, 4.0])  # corrupt only the first m = 3
    # remaining equations are exact, so expected [2, -3, 0.5]
    check(markov(y, U, 3, truncate=True), [2.0, -3.0, 0.5])


def test_second_call_with_truncate_changed():
    u = np.array([1.0, 2.0, 1.0])
    y = np.array([1.0, 5.0, 3.0])
    # all equations: (1 + 10 + 3) / (1 + 4 + 1) = 14/6
    check(markov(y, u, 1), 14.0 / 6.0)
    # without the first m = 1 equation: (10 + 3) / (4 + 1) = 13/5
    check(markov(y, u, 1, truncate=True), 13.0 / 5.0)


def test_second_call_after_output_changed_in_place():
    y = simulate(U)
    check(markov(y, U, 3), [2.0, -3.0, 0.5])
    y *= 4.0
    # 4 * [2, -3, 0.5] = [8, -12, 2]
    check(markov(y, U, 3), [8.0, -12.0, 2.0])


def test_dt_true_does_not_scale():
    # unspecified sampling time: expected [2, -3, 0.5]
    check(markov(simulate(U), U, 3, dt=True), [2.0, -3.0, 0.5])


def test_dt_scales_to_unit_area_impulse_response():
    # unit-area impulse has height 1/dt, so H/dt = [2, -3, 0.5] / 0.5
    check(markov(simulate(U), U, 3, dt=0.5), [4.0, -6.0, 1.0])


def test_second_call_with_dt_changed():
    y = simulate(U)
    # [2, -3, 0.5] / 0.5 = [4, -6, 1]
    check(markov(y, U, 3, dt=0.5), [4.0, -6.0, 1.0])
    # [2, -3, 0.5] / 0.25 = [8, -12, 2]
    check(markov(y, U, 3, dt=0.25), [8.0, -12.0, 2.0])


def test_time_response_data_uses_its_time_step():
    data = make_data(0.5)
    # default dt = 0.5: [2, -3, 0.5] / 0.5 = [4, -6, 1]
    check(markov(data, 3), [4.0, -6.0, 1.0])


def test_time_response_data_second_call_with_dt_true():
    data = make_data(0.5)
    # [2, -3, 0.5] / 0.5 = [4, -6, 1]
    check(markov(data, m=3), [4.0, -6.0, 1.0])
    # dt=True: unscaled [2, -3, 0.5]
    check(markov(data, m=3, dt=True), [2.0, -3.0, 0.5])


def test_very_small_output():
    y = simulate(U) * 1e-12
    # [2, -3, 0.5] * 1e-12
    check(markov(y, U, 3), [2e-12, -3e-12, 0.5e-12])


def test_very_large_output():
    y = simulate(U) * 1e12
    # [2, -3, 0.5] * 1e12
    check(markov(y, U, 3), [2e12, -3e12, 0.5e12])


def test_very_small_input_gives_large_parameters():
    y = simulate(U)
    # H = y/u, so [2, -3, 0.5] / 1e-12
    check(markov(y, U * 1e-12, 3), [2e12, -3e12, 0.5e12])


def test_very_large_input_gives_small_parameters():
    y = simulate(U)
    # [2, -3, 0.5] / 1e12
    check(markov(y, U * 1e12, 3), [2e-12, -3e-12, 0.5e-12])


def test_very_small_dt():
    # [2, -3, 0.5] / 1e-12
    check(markov(simulate(U), U, 3, dt=1e-12), [2e12, -3e12, 0.5e12])


def test_very_large_dt():
    # [2, -3, 0.5] / 1e12
    check(markov(simulate(U), U, 3, dt=1e12), [2e-12, -3e-12, 0.5e-12])


def test_warns_when_data_shorter_than_m():
    u = np.array([1.0, 2.0, -1.0])
    y = np.array([2.0, 1.0, -7.5])
    # 3 samples < m = 5, so the problem is ill-posed
    with pytest.warns(Warning):
        markov(y, u, 5)


# LOOKS WRONG: "m defaults to len(U)", but I would expect the number of time samples; for a 2D U with time in columns, len(U) is the number of inputs.
# LOOKS WRONG: the example fits m=3 to tf([1], [1, 0.5], True), but I would expect an FIR system; its C A^k B = (-0.5)^k never vanishes, contrary to the stated assumption.
# LOOKS WRONG: "If the array is 1D, the system is assumed to be single input" is said of Y, but I would expect "single output", since Y holds outputs.
# LOOKS WRONG: the text says `YY` is a "1D or 3D array", but I would expect "1D or 2D", as stated for TimeResponseData and for the transpose layout.
# LOOKS WRONG: reference [1] is dated 2012, but I would expect 1993 for Journal of Guidance, Control, and Dynamics volume 16, issue 2.
# NOT SETTLED: the layout of H for several inputs or outputs; is it (outputs, inputs, m), or the blocks [D CB ...] joined side by side?
