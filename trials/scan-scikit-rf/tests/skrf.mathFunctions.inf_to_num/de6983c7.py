import numpy as np
import pytest

from skrf.mathFunctions import inf_to_num

# The documentation gives no magnitude for "large". This deliberately modest
# lower bound only checks that the replacement is not a small number.
LARGE = 1e6


def test_positive_inf_scalar_becomes_large_positive_number():
    out = inf_to_num(np.inf)
    assert np.ndim(out) == 0  # number in, number out
    assert np.isfinite(out)  # inf is replaced
    assert out > LARGE  # +inf -> large, same sign


def test_negative_inf_scalar_becomes_large_negative_number():
    out = inf_to_num(-np.inf)
    assert np.ndim(out) == 0  # number in, number out
    assert np.isfinite(out)  # -inf is replaced
    assert out < -LARGE  # -inf -> large, same sign


@pytest.mark.parametrize("value", [0.0, 1.0, -2.5, 1234.5])
def test_finite_scalar_is_unchanged(value):
    out = inf_to_num(value)
    assert out == value  # only +/- inf is replaced


def test_array_infs_replaced_and_finite_values_kept():
    x = np.array([1.0, np.inf, -3.5, -np.inf, 0.0])
    out = inf_to_num(x)
    assert out.shape == (5,)  # same shape as input
    assert np.all(np.isfinite(out))  # no inf remains
    assert out[0] == 1.0  # finite, unchanged
    assert out[1] > LARGE  # +inf -> large positive
    assert out[2] == -3.5  # finite, unchanged
    assert out[3] < -LARGE  # -inf -> large negative
    assert out[4] == 0.0  # finite, unchanged


def test_multidimensional_array_keeps_shape():
    x = np.array([[np.inf, 2.0], [3.0, -np.inf]])
    out = inf_to_num(x)
    assert out.shape == (2, 2)  # same shape as input
    assert np.all(np.isfinite(out))  # no inf remains
    assert out[0, 0] > LARGE  # +inf -> large positive
    assert out[0, 1] == 2.0  # finite, unchanged
    assert out[1, 0] == 3.0  # finite, unchanged
    assert out[1, 1] < -LARGE  # -inf -> large negative


def test_array_without_inf_is_unchanged():
    x = np.array([-10.0, 0.0, 10.0])
    out = inf_to_num(x.copy())
    np.testing.assert_array_equal(out, x)  # nothing to replace


def test_list_input_is_accepted_as_array_like():
    out = np.asarray(inf_to_num([np.inf, 5.0, -np.inf]))
    assert out.shape == (3,)  # three elements in, three out
    assert np.all(np.isfinite(out))  # no inf remains
    assert out[0] > LARGE  # +inf -> large positive
    assert out[1] == 5.0  # finite, unchanged
    assert out[2] < -LARGE  # -inf -> large negative


def test_complex_array_has_no_inf_in_either_part():
    x = np.array([complex(np.inf, 1.0), complex(2.0, -np.inf), 3.0 + 4.0j])
    out = inf_to_num(x)
    assert out.shape == (3,)  # same shape as input
    assert out[0].real > LARGE  # real +inf -> large positive
    assert out[0].imag == 1.0  # finite part, unchanged
    assert out[1].real == 2.0  # finite part, unchanged
    assert out[1].imag < -LARGE  # imaginary -inf -> large negative
    assert out[2] == 3.0 + 4.0j  # finite, unchanged


# LOOKS WRONG: "Input without with +/- inf replaced by large numbers", expected "Input with +/- inf replaced by large numbers", because "without with" is contradictory.
# LOOKS WRONG: return type "Number of array_like", expected "number or array_like", because the parameter may be either one.

# NOT SETTLED: the replacement values are only called "large numbers"; what exact value should each of +inf and -inf become?
# NOT SETTLED: it is not said whether an input array is modified in place; should the caller's array stay unchanged?
