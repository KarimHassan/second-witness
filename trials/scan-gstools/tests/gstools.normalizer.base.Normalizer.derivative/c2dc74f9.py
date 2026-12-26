import numpy as np
import pytest

from gstools.normalizer.base import Normalizer


def _numerical_derivative(norm, x, h=1e-5):
    # central difference: (f(x + h) - f(x - h)) / (2 * h), with f = normalize
    x = np.asarray(x, dtype=float)
    upper = np.asarray(norm.normalize(x + h), dtype=float)
    lower = np.asarray(norm.normalize(x - h), dtype=float)
    return (upper - lower) / (2.0 * h)


def test_derivative_returns_ndarray_for_list_input():
    result = Normalizer().derivative([0.5, 1.0, 2.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)  # one factor for each of the 3 input values


@pytest.mark.parametrize(
    "data",
    [
        [0.1, 0.5, 1.0, 2.0, 10.0],
        [-10.0, -2.0, -0.5, 0.25, 3.0],
        [[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]],
    ],
)
def test_derivative_matches_slope_of_normalize(data):
    norm = Normalizer()
    # expected_i = (normalize(x_i + 1e-5) - normalize(x_i - 1e-5)) / 2e-5
    expected = _numerical_derivative(norm, data)
    result = norm.derivative(data)
    assert result.shape == np.shape(data)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-8)


def test_derivative_of_integer_input_matches_slope_of_normalize():
    norm = Normalizer()
    data = np.array([1, 2, 7], dtype=int)
    # expected_i = (normalize(x_i + 1e-5) - normalize(x_i - 1e-5)) / 2e-5
    expected = _numerical_derivative(norm, data)
    np.testing.assert_allclose(
        norm.derivative(data), expected, rtol=1e-6, atol=1e-8
    )


def test_derivative_turns_normal_pdf_into_a_normalized_target_pdf():
    norm = Normalizer()
    x = np.linspace(-12.0, 12.0, 4801)
    y = np.asarray(norm.normalize(x), dtype=float)
    # standard normal PDF: exp(-y**2 / 2) / sqrt(2 * pi)
    normal_pdf = np.exp(-0.5 * y**2) / np.sqrt(2.0 * np.pi)
    target_pdf = normal_pdf * norm.derivative(x)
    # trapezoidal rule: sum((p_i + p_{i+1}) / 2 * (x_{i+1} - x_i))
    area = np.sum(0.5 * (target_pdf[1:] + target_pdf[:-1]) * np.diff(x))
    # a probability density integrates to 1
    assert area == pytest.approx(1.0, abs=1e-6)


# NOT SETTLED: the documentation does not say which transformation the base Normalizer applies; is it meant to be the identity, so that the derivative is 1 everywhere?
