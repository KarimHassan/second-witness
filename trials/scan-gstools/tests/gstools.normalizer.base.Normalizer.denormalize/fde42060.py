import numpy as np
import pytest

from gstools.normalizer.base import Normalizer

# Standard-normal-like values of both signs.
NORMAL_VALUES = [-2.5, -1.0, -0.25, 0.3, 1.0, 2.5]


def test_denormalize_returns_ndarray_for_list_input():
    result = Normalizer().denormalize(NORMAL_VALUES)
    assert isinstance(result, np.ndarray)
    assert result.shape == (6,)  # 6 input values -> 6 output values


def test_denormalize_returns_ndarray_for_tuple_input():
    result = Normalizer().denormalize(tuple(NORMAL_VALUES))
    assert isinstance(result, np.ndarray)
    assert result.shape == (6,)  # 6 input values -> 6 output values


@pytest.mark.parametrize("shape", [(6,), (2, 3), (3, 2), (1, 2, 3)])
def test_denormalize_preserves_shape(shape):
    data = np.array(NORMAL_VALUES).reshape(shape)
    result = Normalizer().denormalize(data)
    assert isinstance(result, np.ndarray)
    assert result.shape == shape  # one output value per input value


def test_denormalize_inverts_normalize():
    norm = Normalizer()
    data = np.array(NORMAL_VALUES)
    result = norm.denormalize(norm.normalize(data))
    # input distribution -> normal -> input distribution gives back the data
    np.testing.assert_allclose(result, data, rtol=1e-12, atol=1e-12)


def test_normalize_inverts_denormalize():
    norm = Normalizer()
    data = np.array(NORMAL_VALUES)
    result = norm.normalize(norm.denormalize(data))
    # normal -> input distribution -> normal gives back the data
    np.testing.assert_allclose(result, data, rtol=1e-12, atol=1e-12)


def test_denormalize_is_independent_of_other_elements():
    norm = Normalizer()
    data = np.array(NORMAL_VALUES)
    full = norm.denormalize(data)
    reversed_result = norm.denormalize(data[::-1])
    # a data transformation maps each value the same way in any order
    np.testing.assert_allclose(reversed_result, full[::-1])


# NOT SETTLED: the documentation does not say which transformation the base Normalizer applies, so no output values are tested; is its denormalize meant to be the identity (e.g. -2.5 -> -2.5)?
