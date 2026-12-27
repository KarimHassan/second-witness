import warnings

import numpy as np
import pytest

from control.statesp import StateSpace


def evaluate(sys, x, **kwargs):
    """Call horner and arrange the result as (noutputs, ninputs)."""
    got = np.asarray(sys.horner(x, **kwargs))
    return got.reshape(sys.noutputs, sys.ninputs)


def first_order(a, b, c, d, dt=0):
    return StateSpace([[a]], [[b]], [[c]], [[d]], dt)


def test_siso_continuous_complex_point():
    sys = first_order(-2.0, 3.0, 4.0, 0.5)
    # 4*3/(1j+2) + 0.5 = 12*(2-1j)/5 + 0.5 = 4.8-2.4j + 0.5 = 5.3-2.4j
    np.testing.assert_allclose(evaluate(sys, 1j), [[5.3 - 2.4j]], rtol=1e-10)


def test_siso_real_point():
    sys = first_order(-2.0, 3.0, 4.0, 0.5)
    # 4*3/(1+2) + 0.5 = 4 + 0.5 = 4.5
    np.testing.assert_allclose(evaluate(sys, 1.0), [[4.5]], rtol=1e-10)


def test_siso_general_complex_point():
    sys = first_order(-1.0, 1.0, 1.0, 0.0)
    # 1/((2+4j)+1) = 1/(3+4j) = (3-4j)/25 = 0.12-0.16j
    np.testing.assert_allclose(
        evaluate(sys, 2 + 4j), [[0.12 - 0.16j]], rtol=1e-10)


def test_discrete_time_evaluates_at_z():
    sys = first_order(0.5, 1.0, 1.0, 0.0, dt=0.1)
    # 1/(1j-0.5) = (-0.5-1j)/1.25 = -0.4-0.8j
    np.testing.assert_allclose(
        evaluate(sys, 1j), [[-0.4 - 0.8j]], rtol=1e-10)


def test_mimo_two_by_two():
    sys = StateSpace([[0, 1], [-2, -3]], np.eye(2), np.eye(2),
                     np.zeros((2, 2)))
    # inv(sI-A) = [[s+3, 1], [-2, s]] / (s^2+3s+2)
    # s=1j: 1/den = 1/(1+3j) = 0.1-0.3j
    # (3+1j)(0.1-0.3j) = 0.6-0.8j;  1*(...) = 0.1-0.3j
    # -2*(...) = -0.2+0.6j;         1j*(...) = 0.3+0.1j
    expected = [[0.6 - 0.8j, 0.1 - 0.3j],
                [-0.2 + 0.6j, 0.3 + 0.1j]]
    np.testing.assert_allclose(evaluate(sys, 1j), expected, rtol=1e-10)


def test_non_square_output_input_ordering():
    sys = StateSpace([[-1]], [[1, 2, 3]], [[1], [10]],
                     [[1, 0, 0], [0, 0, 1]])
    # G = C*B/(s+1) + D, s=1: C*B = [[1,2,3],[10,20,30]], divide by 2
    # = [[0.5,1,1.5],[5,10,15]], plus D
    expected = [[1.5, 1.0, 1.5],
                [5.0, 10.0, 16.0]]
    np.testing.assert_allclose(evaluate(sys, 1.0), expected, rtol=1e-10)


def test_very_small_result_from_small_input_gain():
    sys = first_order(-2.0, 1e-12, 1.0, 0.0)
    # 1e-12/(1j+2) = 1e-12*(2-1j)/5 = 4e-13-2e-13j
    np.testing.assert_allclose(
        evaluate(sys, 1j), [[4e-13 - 2e-13j]], rtol=1e-6, atol=0)


def test_very_large_result_from_large_input_gain():
    sys = first_order(-2.0, 1e12, 1.0, 0.0)
    # 1e12/(1j+2) = 1e12*(2-1j)/5 = 4e11-2e11j
    np.testing.assert_allclose(
        evaluate(sys, 1j), [[4e11 - 2e11j]], rtol=1e-6, atol=0)


def test_very_fast_system_gives_small_result():
    sys = first_order(-2e12, 1.0, 1.0, 0.0)
    # 1/(1e12j+2e12) = 1e-12*(2-1j)/5 = 4e-13-2e-13j
    np.testing.assert_allclose(
        evaluate(sys, 1e12j), [[4e-13 - 2e-13j]], rtol=1e-6, atol=0)


def test_very_slow_system_gives_large_result():
    sys = first_order(-2e-12, 1.0, 1.0, 0.0)
    # 1/(1e-12j+2e-12) = 1e12*(2-1j)/5 = 4e11-2e11j
    np.testing.assert_allclose(
        evaluate(sys, 1e-12j), [[4e11 - 2e11j]], rtol=1e-6, atol=0)


def test_second_call_with_new_point():
    sys = first_order(-2.0, 3.0, 4.0, 0.5)
    first = evaluate(sys, 1j).copy()
    second = evaluate(sys, 2j)
    # 12/(2+1j) + 0.5 = 5.3-2.4j
    np.testing.assert_allclose(first, [[5.3 - 2.4j]], rtol=1e-10)
    # 12/(2+2j) + 0.5 = 3-3j + 0.5 = 3.5-3j
    np.testing.assert_allclose(second, [[3.5 - 3j]], rtol=1e-10)


def test_earlier_result_not_overwritten_by_second_call():
    sys = first_order(-2.0, 3.0, 4.0, 0.5)
    first = sys.horner(1j)
    sys.horner(2j)
    # 12/(2+1j) + 0.5 = 5.3-2.4j
    np.testing.assert_allclose(
        np.asarray(first).reshape(1, 1), [[5.3 - 2.4j]], rtol=1e-10)


def test_pole_warns_by_default():
    sys = first_order(2.0, 1.0, 1.0, 0.0)
    with pytest.warns(Warning):
        sys.horner(2.0)


def test_pole_warning_can_be_disabled_after_warning_call():
    sys = first_order(2.0, 1.0, 1.0, 0.0)
    with pytest.warns(Warning):
        sys.horner(2.0, warn_infinite=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sys.horner(2.0, warn_infinite=False)
    assert len(caught) == 0


def test_regular_point_after_pole_is_unaffected():
    sys = first_order(2.0, 1.0, 1.0, 0.0)
    sys.horner(2.0, warn_infinite=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = evaluate(sys, 4.0)
    # 1/(4-2) = 0.5
    np.testing.assert_allclose(got, [[0.5]], rtol=1e-10)
    assert len(caught) == 0

# LOOKS WRONG: the return type is stated as "complex", I would expect a complex array with one entry per output-input pair, because a state space system may have several inputs and outputs.

# NOT SETTLED: the shape of the returned value (including for SISO systems) is not stated; what exact array shape should `horner` return?
# NOT SETTLED: the value returned when `x` is a pole is not stated; should it be inf, nan or complex infinity, including for MIMO entries?
