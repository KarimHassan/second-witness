import numpy as np
import pytest

from gstools.covmodel.models import Cubic


def _cor(h, **kwargs):
    return np.asarray(Cubic(**kwargs).cor(h), dtype=float)


def test_cor_at_origin_is_one():
    # 1 - 0 + 0 - 0 + 0 = 1
    assert _cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "h, expected",
    [
        # 1 - 7*0.01 + 8.75*0.001 - 3.5*0.00001 + 0.75*0.0000001
        (0.1, 0.938715075),
        # 1 - 0.4375 + 0.13671875 - 0.00341796875 + 0.0000457763671875
        (0.25, 0.6958465576171875),
        # 1 - 1.75 + 1.09375 - 0.109375 + 0.005859375
        (0.5, 0.240234375),
        # 1 - 3.9375 + 3.69140625 - 0.83056640625 + 0.1001129150390625
        (0.75, 0.0234527587890625),
    ],
)
def test_cor_inside_range(h, expected):
    assert _cor(h) == pytest.approx(expected, rel=1e-12)


def test_cor_at_range_limit_is_zero():
    # 1 - 7 + 8.75 - 3.5 + 0.75 = 0
    assert _cor(1.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("h", [1.001, 1.5, 2.0, 10.0, 1e6])
def test_cor_beyond_range_is_zero(h):
    # second branch of the definition: 0
    assert _cor(h) == pytest.approx(0.0, abs=1e-12)


def test_cor_array_input_mixes_both_branches():
    h = np.array([0.0, 0.5, 1.0, 2.0])
    # 1; 0.240234375 (see h = 0.5 above); 0; 0
    expected = np.array([1.0, 0.240234375, 0.0, 0.0])
    result = _cor(h)
    assert result.shape == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_cor_preserves_2d_shape():
    h = np.array([[0.1, 0.25], [0.75, 3.0]])
    # values as derived in test_cor_inside_range; 0 beyond the range
    expected = np.array(
        [[0.938715075, 0.6958465576171875], [0.0234527587890625, 0.0]]
    )
    result = _cor(h)
    assert result.shape == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_cor_matches_polynomial_on_grid():
    h = np.linspace(0.0, 0.99, 100)
    # documented polynomial with s*r/l = h
    expected = 1 - 7 * h**2 + 35 / 4 * h**3 - 7 / 2 * h**5 + 3 / 4 * h**7
    np.testing.assert_allclose(_cor(h), expected, rtol=1e-10, atol=1e-12)


def test_cor_quadratic_behaviour_near_origin():
    h = 1e-4
    # (1 - cor(h)) / h^2 = 7 - 8.75*h + ... = 7 - 0.000875 = 6.999125
    assert (1.0 - _cor(h)) / h**2 == pytest.approx(6.999125, rel=1e-6)


def test_cor_is_monotonically_non_increasing():
    h = np.linspace(0.0, 1.5, 301)
    # derivative of the documented polynomial is <= 0 on [0, 1], then constant 0
    assert np.all(np.diff(_cor(h)) <= 1e-12)


def test_cor_is_independent_of_model_scaling():
    # normalized correlation of h: var, len_scale and nugget do not enter
    result = _cor(0.5, var=3.0, len_scale=7.0, nugget=0.2)
    assert result == pytest.approx(0.240234375, rel=1e-12)


# LOOKS WRONG: the docstring of cor says "Spherical normalized correlation function", I would expect "Cubic normalized correlation function", because the class is Cubic and the documented polynomial is not the spherical model.
