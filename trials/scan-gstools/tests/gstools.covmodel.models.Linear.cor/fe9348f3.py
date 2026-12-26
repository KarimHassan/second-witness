import numpy as np
import pytest

from gstools.covmodel.models import Linear


def make_model(**kwargs):
    # len_scale = 1 and s = 1, so the argument of cor equals r
    params = {"dim": 1, "len_scale": 1.0, "rescale": 1.0}
    params.update(kwargs)
    return Linear(**params)


def test_cor_at_origin_is_one():
    # 1 - 0 = 1
    assert np.asarray(make_model().cor(0.0)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "h, expected",
    [
        (0.1, 0.9),  # 1 - 0.1 = 0.9
        (0.25, 0.75),  # 1 - 0.25 = 0.75
        (0.5, 0.5),  # 1 - 0.5 = 0.5
        (0.75, 0.25),  # 1 - 0.75 = 0.25
        (0.999, 0.001),  # 1 - 0.999 = 0.001
    ],
)
def test_cor_inside_range_is_linear(h, expected):
    assert np.asarray(make_model().cor(h)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "h",
    [
        1.0,  # r >= l/s = 1, so 0
        1.001,  # beyond range, so 0 (not 1 - 1.001 = -0.001)
        2.0,  # beyond range, so 0 (not 1 - 2 = -1)
        100.0,  # beyond range, so 0 (not 1 - 100 = -99)
    ],
)
def test_cor_at_and_beyond_range_is_zero(h):
    assert np.asarray(make_model().cor(h)) == pytest.approx(0.0, abs=1e-12)


def test_cor_array_input():
    h = np.array([0.0, 0.2, 0.6, 1.0, 1.5])
    # [1 - 0, 1 - 0.2, 1 - 0.6, 0, 0]
    expected = np.array([1.0, 0.8, 0.4, 0.0, 0.0])
    result = np.asarray(make_model().cor(h))
    assert result.shape == h.shape
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_cor_two_dimensional_array_keeps_shape():
    h = np.array([[0.3, 0.7], [1.2, 0.0]])
    # [[1 - 0.3, 1 - 0.7], [0, 1 - 0]]
    expected = np.array([[0.7, 0.3], [0.0, 1.0]])
    result = np.asarray(make_model().cor(h))
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_cor_does_not_modify_input():
    h = np.array([0.2, 0.8, 1.4])
    original = h.copy()
    make_model().cor(h)
    np.testing.assert_array_equal(h, original)


def test_cor_is_independent_of_variance_and_nugget():
    h = np.array([0.0, 0.4, 2.0])
    # correlation is normalized: [1 - 0, 1 - 0.4, 0]
    expected = np.array([1.0, 0.6, 0.0])
    result = np.asarray(make_model(var=5.0, nugget=2.0).cor(h))
    np.testing.assert_allclose(result, expected, atol=1e-12)


# NOT SETTLED: the argument h of cor is not defined, so only len_scale = 1 and s = 1 are tested; is h equal to s*r/len_scale, with cor(h) = max(1 - h, 0) for any len_scale and rescale?
