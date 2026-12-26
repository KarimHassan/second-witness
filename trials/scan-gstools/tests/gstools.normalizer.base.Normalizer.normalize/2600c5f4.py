import numpy as np
import pytest

from gstools.normalizer.base import Normalizer

# The documentation gives no formula for the base-class transformation, so no
# test compares normalize() with assumed numbers. The tests check the stated
# return type and the relations to denormalize() and derivative().

# Positive, distinct, non-normal sample values.
DATA = [0.2, 0.5, 1.0, 1.7, 3.0, 8.0]


@pytest.mark.parametrize(
    "data",
    [DATA, tuple(DATA), np.array(DATA)],
    ids=["list", "tuple", "ndarray"],
)
def test_normalize_returns_ndarray_for_array_like(data):
    result = Normalizer().normalize(data)
    assert isinstance(result, np.ndarray)
    # one normalized value per input value: 6 in, 6 out
    assert result.shape == (6,)
    assert np.all(np.isfinite(result))


def test_normalize_keeps_two_dimensional_shape():
    data = np.array(DATA).reshape(2, 3)
    result = Normalizer().normalize(data)
    # 6 values arranged as 2 x 3 stay 2 x 3
    assert result.shape == (2, 3)


def test_normalize_accepts_integer_input():
    norm = Normalizer()
    # integers 1, 2, 3 are the same data as floats 1.0, 2.0, 3.0
    np.testing.assert_allclose(
        norm.normalize([1, 2, 3]), norm.normalize([1.0, 2.0, 3.0])
    )


def test_normalize_is_pointwise():
    norm = Normalizer()
    full = norm.normalize(DATA)
    # transforming each value alone must give the same entry as in the batch
    single = [norm.normalize([value])[0] for value in DATA]
    np.testing.assert_allclose(single, full)


def test_denormalize_inverts_normalize():
    norm = Normalizer()
    # back to the input distribution: denormalize(normalize(x)) = x
    result = norm.denormalize(norm.normalize(DATA))
    np.testing.assert_allclose(result, DATA)


def test_normalize_slope_matches_derivative():
    norm = Normalizer()
    data = np.array(DATA)
    step = 1e-6
    # change of variables: p_target(x) = p_normal(T(x)) * |dT/dx|
    # central difference: dT/dx = (T(x + h) - T(x - h)) / (2 h)
    slope = (norm.normalize(data + step) - norm.normalize(data - step)) / (
        2 * step
    )
    np.testing.assert_allclose(np.abs(slope), norm.derivative(data), rtol=1e-5)


# NOT SETTLED: no formula or default parameters are given for the base-class transformation (e.g. identity or another map), so what values should Normalizer().normalize(x) return?
