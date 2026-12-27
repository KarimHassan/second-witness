import warnings

import numpy as np
import pytest

from control.xferfcn import TransferFunction


def _scalar(result):
    # A SISO system at one point has exactly one value, whatever its container.
    return complex(np.asarray(result).item())


def _matrix(result, noutputs, ninputs):
    # One point gives noutputs * ninputs values, ordered (output, input).
    arr = np.asarray(result)
    assert arr.size == noutputs * ninputs
    return arr.reshape(noutputs, ninputs)


def test_siso_real_point():
    sys = TransferFunction([1, 2], [1, 3, 5])
    # (1 + 2) / (1 + 3 + 5) = 3/9
    assert _scalar(sys.horner(1.0)) == pytest.approx(1 / 3)


def test_siso_imaginary_point():
    sys = TransferFunction([1, 2], [1, 3, 5])
    # (2+1j) / (-1+3j+5) = (2+1j)(4-3j)/25 = (11-2j)/25
    assert _scalar(sys.horner(1j)) == pytest.approx((11 - 2j) / 25)


def test_siso_general_complex_point():
    sys = TransferFunction([1], [1, 3])
    # 1 / (-1+2j+3) = 1/(2+2j) = 0.25-0.25j
    assert _scalar(sys.horner(-1 + 2j)) == pytest.approx(0.25 - 0.25j)


def test_conjugate_point_gives_conjugate_value():
    sys = TransferFunction([1, 2], [1, 3, 5])
    # real coefficients: H(-1j) = conj((11-2j)/25) = (11+2j)/25
    assert _scalar(sys.horner(-1j)) == pytest.approx((11 + 2j) / 25)


def test_value_at_origin():
    sys = TransferFunction([3, 2], [1, 5, 4])
    # (0 + 2) / (0 + 0 + 4) = 0.5
    assert _scalar(sys.horner(0)) == pytest.approx(0.5)


def test_value_at_zero_of_system():
    sys = TransferFunction([1, -2], [1, 1])
    # (2 - 2) / (2 + 1) = 0
    assert _scalar(sys.horner(2)) == pytest.approx(0)


def test_high_order_polynomials():
    sys = TransferFunction([2, 0, -1, 3], [1, 1, 0, 0, 1])
    # num: 2*8 - 2 + 3 = 17; den: 16 + 8 + 1 = 25
    assert _scalar(sys.horner(2)) == pytest.approx(17 / 25)


def test_improper_system():
    sys = TransferFunction([1, 0, 1], [1])
    # (2j)**2 + 1 = -3
    assert _scalar(sys.horner(2j)) == pytest.approx(-3)


def test_static_gain():
    sys = TransferFunction([6], [4])
    # 6/4 = 1.5, independent of x
    assert _scalar(sys.horner(3 + 7j)) == pytest.approx(1.5)


def test_discrete_with_sample_time():
    sys = TransferFunction([1, 0], [1, -0.5], 0.1)
    # x is z itself: -1 / (-1 - 0.5) = 2/3
    assert _scalar(sys.horner(-1)) == pytest.approx(2 / 3)


def test_discrete_unspecified_sample_time():
    sys = TransferFunction([1], [1, -0.5], True)
    # 1 / (1j - 0.5) = (-0.5-1j)/1.25 = -0.4-0.8j
    assert _scalar(sys.horner(1j)) == pytest.approx(-0.4 - 0.8j)


def test_mimo_square():
    num = [[[1], [2]], [[1, 1], [1, 0]]]
    den = [[[1, 1], [1, 2]], [[1, 3], [1, 0, 1]]]
    sys = TransferFunction(num, den)
    # at 2: 1/(2+1), 2/(2+2); (2+1)/(2+3), 2/(4+1)
    expected = np.array([[1 / 3, 1 / 2], [3 / 5, 2 / 5]])
    np.testing.assert_allclose(_matrix(sys.horner(2), 2, 2), expected)


def test_mimo_non_square():
    num = [[[1], [2], [3]], [[4], [5], [6]]]
    den = [[[1, 0], [1, 1], [1, 2]], [[1, 3], [1, 4], [1, 5]]]
    sys = TransferFunction(num, den)
    # at 1j: each entry is k / (1j + a)
    expected = np.array([
        [1 / (1j + 0), 2 / (1j + 1), 3 / (1j + 2)],
        [4 / (1j + 3), 5 / (1j + 4), 6 / (1j + 5)],
    ])
    np.testing.assert_allclose(_matrix(sys.horner(1j), 2, 3), expected)


def test_pole_warns_by_default():
    sys = TransferFunction([1], [1, -1])
    # den at 1: 1 - 1 = 0, so x is a pole
    with pytest.warns(Warning):
        result = sys.horner(1)
    # 1/0 is not finite
    assert not np.isfinite(_scalar(result))


def test_pole_warning_can_be_disabled():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = sys.horner(1, warn_infinite=False)
    # 1/0 is not finite
    assert not np.isfinite(_scalar(result))


def test_no_warning_away_from_pole():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = sys.horner(3)
    # 1 / (3 - 1) = 0.5
    assert _scalar(result) == pytest.approx(0.5)


# LOOKS WRONG: `horner` is documented to return `complex`, I would expect an array of values ordered (noutputs, ninputs), because a MIMO system has more than one value at each point.
# LOOKS WRONG: the class docs call `z` the "delay operator", I would expect the forward-shift (advance) operator, because the delay operator is z**-1.

# NOT SETTLED: the return shape and accepted form of `x` are not defined; may `x` be a 1D array, and what exact shape is returned for scalar and array inputs, including SISO systems?
