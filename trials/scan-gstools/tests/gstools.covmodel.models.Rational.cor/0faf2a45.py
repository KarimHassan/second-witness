import numpy as np
import pytest

from gstools.covmodel.models import Rational


def test_default_alpha_is_one():
    model = Rational()
    # alpha = 1, h = 2: (1 + 2^2 / 1)^-1 = 1/5 = 0.2
    assert model.cor(2.0) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "alpha, h, expected",
    [
        # (1 + 0 / 1)^-1 = 1
        (1.0, 0.0, 1.0),
        # (1 + 1 / 1)^-1 = 1/2
        (1.0, 1.0, 0.5),
        # (1 + 9 / 1)^-1 = 1/10
        (1.0, 3.0, 0.1),
        # (1 + 1 / 2)^-2 = 1.5^-2 = 4/9
        (2.0, 1.0, 4.0 / 9.0),
        # (1 + 4 / 2)^-2 = 3^-2 = 1/9
        (2.0, 2.0, 1.0 / 9.0),
        # (1 + 4 / 4)^-4 = 2^-4 = 1/16
        (4.0, 2.0, 1.0 / 16.0),
        # (1 + 2.25 / 0.75)^-0.75 = 4^-0.75 = 2^-1.5 = 1 / (2 * sqrt(2))
        (0.75, 1.5, 1.0 / (2.0 * np.sqrt(2.0))),
        # (1 + 1 / 10)^-10 = 1 / 1.1^10 = 1 / 2.5937424601
        (10.0, 1.0, 1.0 / 2.5937424601),
    ],
)
def test_cor_matches_documented_formula(alpha, h, expected):
    model = Rational(alpha=alpha)
    assert model.cor(h) == pytest.approx(expected, rel=1e-12)


def test_cor_accepts_arrays():
    model = Rational(alpha=1.0)
    h = np.array([0.0, 0.5, 1.0, 2.0])
    # 1 / (1 + h^2): 1, 1/1.25 = 0.8, 1/2 = 0.5, 1/5 = 0.2
    expected = np.array([1.0, 0.8, 0.5, 0.2])
    result = model.cor(h)
    assert result.shape == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_cor_preserves_two_dimensional_shape():
    model = Rational(alpha=2.0)
    h = np.array([[0.0, 1.0], [2.0, 4.0]])
    # (1 + h^2 / 2)^-2: 1, 1.5^-2 = 4/9, 3^-2 = 1/9, 9^-2 = 1/81
    expected = np.array([[1.0, 4.0 / 9.0], [1.0 / 9.0, 1.0 / 81.0]])
    result = model.cor(h)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.75, 1.0, 5.0, 50.0])
def test_cor_is_one_at_origin_and_decreasing(alpha):
    model = Rational(alpha=alpha)
    result = model.cor(np.linspace(0.0, 5.0, 101))
    # (1 + 0)^-alpha = 1
    assert result[0] == pytest.approx(1.0)
    assert np.all(np.diff(result) < 0)
    assert np.all(result > 0)


def test_cor_approaches_gaussian_for_large_alpha():
    # Gaussian limit at h = 1: exp(-1) = 0.367879...
    gauss = np.exp(-1.0)
    # (1 + 1/5)^-5 = 1 / 2.48832 = 0.401878
    low = Rational(alpha=5.0).cor(1.0)
    # (1 + 1/50)^-50 = 1.02^-50 = 0.371528
    high = Rational(alpha=50.0).cor(1.0)
    assert low == pytest.approx(1.0 / 2.48832, rel=1e-12)
    assert high == pytest.approx(0.371528, abs=1e-6)
    assert abs(high - gauss) < abs(low - gauss)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cor_does_not_depend_on_dim_var_len_scale_or_nugget(dim):
    model = Rational(dim=dim, var=3.0, len_scale=7.0, nugget=0.5, alpha=2.0)
    # normalized correlation: (1 + 1 / 2)^-2 = 4/9
    assert model.cor(1.0) == pytest.approx(4.0 / 9.0, rel=1e-12)


# LOOKS WRONG: rho = (1 + (s r/l)^2 / alpha)^-alpha with s=1 is attributed to Rasmussen 2003, I would expect (1 + r^2 / (2 alpha l^2))^-alpha with limit exp(-r^2 / (2 l^2)), because that is the rational quadratic defined there (equivalent to s = 1/sqrt(2)).
# LOOKS WRONG: alpha "should be > 0.5" but the standard range is [0.5, 50], I would expect an open lower bound, because the two disagree at 0.5 and the integral of the correlation diverges there.
