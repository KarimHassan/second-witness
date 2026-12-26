import numpy as np
import pytest

from gstools.transform.array import array_to_lognormal


def test_zero_maps_to_one():
    result = array_to_lognormal(np.array([0.0]))
    # exp(0) = 1
    np.testing.assert_allclose(result, [1.0], rtol=1e-12)


def test_known_values():
    field = np.array([-2.0, -1.0, 0.5, 1.0, 2.0])
    expected = np.array(
        [
            0.1353352832366127,  # exp(-2) = 1 / e^2
            0.36787944117144233,  # exp(-1) = 1 / e
            1.6487212707001282,  # exp(0.5) = sqrt(e)
            2.718281828459045,  # exp(1) = e
            7.38905609893065,  # exp(2) = e^2
        ]
    )
    np.testing.assert_allclose(array_to_lognormal(field), expected, rtol=1e-12)


def test_logarithms_of_integers():
    field = np.array([np.log(2.0), np.log(5.0), np.log(10.0)])
    # exp(ln 2) = 2, exp(ln 5) = 5, exp(ln 10) = 10
    expected = np.array([2.0, 5.0, 10.0])
    np.testing.assert_allclose(array_to_lognormal(field), expected, rtol=1e-12)


@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 2, 3)])
def test_shape_preserved_and_elementwise(shape):
    field = np.log(np.arange(1.0, 7.0)).reshape(shape)
    # exp(ln k) = k for k = 1..6, each in its original position
    expected = np.arange(1.0, 7.0).reshape(shape)
    result = array_to_lognormal(field)
    assert result.shape == shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_output_is_positive():
    field = np.array([-30.0, -5.0, 0.0, 5.0, 30.0])
    # exp(x) > 0 for every finite x; exp(-30) is about 9.4e-14
    assert np.all(array_to_lognormal(field) > 0)


def test_log_of_output_recovers_input():
    field = np.random.default_rng(1234).normal(size=100)
    # ln(exp(x)) = x
    result = array_to_lognormal(field.copy())
    np.testing.assert_allclose(np.log(result), field, rtol=1e-12, atol=1e-12)


def test_sum_becomes_product():
    a = np.array([-1.0, 0.3, 2.0])
    b = np.array([0.5, -0.7, 1.0])
    # exp(a + b) = exp(a) * exp(b)
    np.testing.assert_allclose(
        array_to_lognormal(a + b),
        array_to_lognormal(a.copy()) * array_to_lognormal(b.copy()),
        rtol=1e-12,
    )
