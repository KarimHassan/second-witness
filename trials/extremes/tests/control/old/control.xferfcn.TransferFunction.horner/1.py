import warnings

import numpy as np
import pytest

from control.xferfcn import TransferFunction


def _siso_value(result):
    """Extract the single value of a SISO evaluation, ignoring array wrapping."""
    arr = np.asarray(result)
    assert arr.size == 1
    return complex(arr.reshape(-1)[0])


def _second_order():
    # G(s) = (s + 3) / (s^2 + 2s + 5)
    return TransferFunction([1, 3], [1, 2, 5])


def test_siso_scalar_input_returns_complex_scalar():
    result = _second_order().horner(1j)
    # documented return type is "complex", so no array dimensions
    assert np.ndim(result) == 0


def test_real_point():
    result = _second_order().horner(2)
    # num = 2 + 3 = 5; den = 4 + 4 + 5 = 13
    assert _siso_value(result) == pytest.approx(5 / 13)


def test_imaginary_axis_point():
    result = _second_order().horner(1j)
    # (3 + j) / (4 + 2j) = (3 + j)(4 - 2j) / 20 = (14 - 2j) / 20
    assert _siso_value(result) == pytest.approx(0.7 - 0.1j)


def test_general_complex_point():
    result = _second_order().horner(-1 + 1j)
    # num = 2 + j; den = (-2j) + (-2 + 2j) + 5 = 3
    assert _siso_value(result) == pytest.approx((2 + 1j) / 3)


def test_conjugate_point_gives_conjugate_value():
    result = _second_order().horner(-1j)
    # real coefficients: G(-j) = conj(G(j)) = 0.7 + 0.1j
    assert _siso_value(result) == pytest.approx(0.7 + 0.1j)


def test_origin():
    result = _second_order().horner(0)
    # 3 / 5 = 0.6
    assert _siso_value(result) == pytest.approx(0.6)


def test_static_gain():
    sys = TransferFunction([6], [2])
    # 6 / 2 = 3, independent of x
    assert _siso_value(sys.horner(4 - 7j)) == pytest.approx(3.0)


def test_repeated_pole_third_order():
    sys = TransferFunction([1], [1, 3, 3, 1])
    # 1 / (1 + j)^3 = 1 / (-2 + 2j) = (-2 - 2j) / 8
    assert _siso_value(sys.horner(1j)) == pytest.approx(-0.25 - 0.25j)


@pytest.mark.parametrize("dt", [True, 0.1])
def test_discrete_time_x_is_z(dt):
    sys = TransferFunction([1, 1], [1, -0.5], dt)
    # (1 + 2j) / (-0.5 + 2j) = (1 + 2j)(-0.5 - 2j) / 4.25 = (3.5 - 3j) / 4.25
    assert _siso_value(sys.horner(2j)) == pytest.approx((3.5 - 3j) / 4.25)


def test_value_at_zero_of_system():
    sys = TransferFunction([1, 1], [1, -0.5], True)
    # numerator: -1 + 1 = 0; denominator: -1.5
    assert _siso_value(sys.horner(-1)) == pytest.approx(0.0)


def test_mimo_each_channel_evaluated_in_output_input_order():
    num = [[[1], [2], [3]],
           [[4], [5], [1, 0]]]
    den = [[[1, 1], [1, 2], [1, 3]],
           [[1, 4], [1, 5], [1, 0, 1]]]
    sys = TransferFunction(num, den)
    result = np.asarray(sys.horner(1)).squeeze()
    expected = np.array([
        [1 / 2, 2 / 3, 3 / 4],  # 1/(1+1), 2/(1+2), 3/(1+3)
        [4 / 5, 5 / 6, 1 / 2],  # 4/(1+4), 5/(1+5), 1/(1+1)
    ])
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected)


def test_pole_warns_by_default():
    sys = TransferFunction([1], [1, -2])
    with pytest.warns(Warning):
        sys.horner(2)


def test_discrete_pole_warns_when_requested():
    sys = TransferFunction([1], [1, -0.5], True)
    with pytest.warns(Warning):
        sys.horner(0.5, warn_infinite=True)


def test_pole_does_not_warn_when_disabled():
    sys = TransferFunction([1], [1, -2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sys.horner(2, warn_infinite=False)
    assert len(caught) == 0


def test_regular_point_does_not_warn():
    sys = _second_order()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sys.horner(1j)
    assert len(caught) == 0


# LOOKS WRONG: horner "Returns complex", I would expect an array indexed by output and input (at least for MIMO), since the class supports MIMO systems and one complex number cannot hold every channel.
# LOOKS WRONG: the class says `z` represents the "delay operator", I would expect the forward shift (advance) operator, since the delay operator is z^-1.

# NOT SETTLED: x is typed as a single "complex", while "inputs ... formatted correctly" is undefined; may x also be an array of frequencies, and if so what shape is returned?
