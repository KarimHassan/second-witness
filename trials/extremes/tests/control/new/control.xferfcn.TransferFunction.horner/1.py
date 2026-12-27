import warnings

import numpy as np
import pytest

from control.xferfcn import TransferFunction


def evaluate(system, x, **kwargs):
    # Drop length-1 axes, since only the values are under test.
    return np.squeeze(np.asarray(system.horner(x, **kwargs)))


def check(got, expected):
    expected = np.asarray(expected)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_first_order_at_real_point():
    sys = TransferFunction([1], [1, 1])
    # 1 / (2 + 1) = 1/3
    check(evaluate(sys, 2 + 0j), 1 / 3)


def test_first_order_on_imaginary_axis():
    sys = TransferFunction([1], [1, 1])
    # 1 / (1j + 1) = (1 - 1j) / 2
    check(evaluate(sys, 1j), 0.5 - 0.5j)


def test_second_order_at_complex_point():
    sys = TransferFunction([1, 2], [1, 3, 5])
    # x = 1+1j, x**2 = 2j
    # num = x + 2 = 3 + 1j
    # den = 2j + 3 + 3j + 5 = 8 + 5j
    # (3+1j)(8-5j) / (64+25) = (29 - 7j) / 89
    check(evaluate(sys, 1 + 1j), (29 - 7j) / 89)


def test_numerator_degree_above_denominator():
    sys = TransferFunction([1, 0, 1], [1, 1])
    # (3**2 + 1) / (3 + 1) = 10/4
    check(evaluate(sys, 3 + 0j), 2.5)


def test_value_at_a_zero_is_zero():
    sys = TransferFunction([1, -2], [1, 1])
    # (2 - 2) / (2 + 1) = 0
    check(evaluate(sys, 2 + 0j), 0)


@pytest.mark.parametrize("dt", [True, 0.1])
def test_discrete_time_evaluates_at_z(dt):
    sys = TransferFunction([1], [1, -0.5], dt)
    # 1 / (1j - 0.5) = (-0.5 - 1j) / 1.25 = -0.4 - 0.8j
    check(evaluate(sys, 1j), -0.4 - 0.8j)


def test_mimo_each_entry_is_output_by_input():
    num = [[[1], [2], [3]], [[4], [5], [1, 0]]]
    den = [[[1, 1], [1, 2], [1, 3]], [[1, 4], [1, 5], [1, 6]]]
    sys = TransferFunction(num, den)
    # at x = 1: row 0 = 1/2, 2/3, 3/4; row 1 = 4/5, 5/6, 1/7
    expected = [[1 / 2, 2 / 3, 3 / 4], [4 / 5, 5 / 6, 1 / 7]]
    check(evaluate(sys, 1 + 0j), expected)


def test_very_small_result_from_small_numerator():
    sys = TransferFunction([3e-12], [1, 2])
    # 3e-12 / (1 + 2) = 1e-12
    check(evaluate(sys, 1 + 0j), 1e-12)


def test_very_large_result_from_large_numerator():
    sys = TransferFunction([3e12], [1, 2])
    # 3e12 / (1 + 2) = 1e12
    check(evaluate(sys, 1 + 0j), 1e12)


def test_very_large_result_from_small_denominator():
    sys = TransferFunction([1], [1e-12, 2e-12])
    # 1 / (1e-12 + 2e-12) = 1 / 3e-12
    check(evaluate(sys, 1 + 0j), 1 / 3e-12)


def test_very_small_result_at_high_frequency():
    sys = TransferFunction([1], [1, 1])
    # 1 / (1 + 1e12j) = (1 - 1e12j) / (1 + 1e24)
    expected = 1 / (1 + 1e24) - 1j * (1e12 / (1 + 1e24))
    check(evaluate(sys, 1e12j), expected)


def test_very_large_result_at_low_frequency():
    sys = TransferFunction([1], [1, 0, 0])
    # 1 / (1e-6)**2 = 1e12; x is close to, but not at, the pole
    check(evaluate(sys, 1e-6 + 0j), 1e12)


def test_rescaled_time_units():
    sys = TransferFunction([1], [1e-12, 1])
    # 1 / (1e-12 * 1e12j + 1) = 1 / (1 + 1j) = 0.5 - 0.5j
    check(evaluate(sys, 1e12j), 0.5 - 0.5j)


def test_second_call_with_new_x():
    sys = TransferFunction([1], [1, 1])
    # 1 / (1 + 1) = 0.5
    check(evaluate(sys, 1 + 0j), 0.5)
    # 1 / (3 + 1) = 0.25
    check(evaluate(sys, 3 + 0j), 0.25)
    # repeat of the first point: 0.5
    check(evaluate(sys, 1 + 0j), 0.5)


def test_pole_warns_by_default():
    sys = TransferFunction([1], [1, -1])
    with pytest.warns(Warning):
        sys.horner(1 + 0j)


def test_pole_warns_when_requested():
    sys = TransferFunction([1], [1, -1])
    with pytest.warns(Warning):
        sys.horner(1 + 0j, warn_infinite=True)


def test_pole_silent_when_warning_disabled():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sys.horner(1 + 0j, warn_infinite=False)


def test_warning_setting_applies_to_each_call():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sys.horner(1 + 0j, warn_infinite=False)
    with pytest.warns(Warning):
        sys.horner(1 + 0j, warn_infinite=True)


def test_no_warning_away_from_pole():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = evaluate(sys, 3 + 0j)
    # 1 / (3 - 1) = 0.5
    check(got, 0.5)


# LOOKS WRONG: horner is documented to return "complex", but I would expect an array with one value per output-input pair for MIMO systems, since a single complex number cannot hold them.
# LOOKS WRONG: the class attribute z is called the "discrete-time delay operator", but I would expect the forward shift (advance) operator, since the delay is z**-1.
