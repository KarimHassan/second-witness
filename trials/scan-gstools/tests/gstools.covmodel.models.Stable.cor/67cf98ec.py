import numpy as np
import pytest

from gstools.covmodel.models import Stable


@pytest.mark.parametrize(
    "alpha, h, expected",
    [
        # 4**1.5 = 8, exp(-8)
        (1.5, 4.0, 0.00033546262790251185),
        # 0.25**1.5 = 0.125, exp(-0.125)
        (1.5, 0.25, 0.8824969025845955),
        # 3**1 = 3, exp(-3)
        (1.0, 3.0, 0.049787068367863944),
        # 2**2 = 4, exp(-4)
        (2.0, 2.0, 0.01831563888873418),
        # 0.5**2 = 0.25, exp(-0.25)
        (2.0, 0.5, 0.7788007830714049),
        # 4**0.5 = 2, exp(-2)
        (0.5, 4.0, 0.1353352832366127),
        # 0.25**0.5 = 0.5, exp(-0.5)
        (0.5, 0.25, 0.6065306597126334),
    ],
)
def test_cor_known_values(alpha, h, expected):
    model = Stable(alpha=alpha)
    assert model.cor(h) == pytest.approx(expected, rel=1e-12)


def test_cor_default_alpha_is_one_point_five():
    model = Stable()
    assert model.alpha == pytest.approx(1.5)
    # 4**1.5 = 8, exp(-8)
    assert model.cor(4.0) == pytest.approx(0.00033546262790251185, rel=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_cor_at_zero_is_one(alpha):
    # 0**alpha = 0, exp(0) = 1
    assert Stable(alpha=alpha).cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_cor_at_one_is_exp_minus_one(alpha):
    # 1**alpha = 1, exp(-1)
    assert Stable(alpha=alpha).cor(1.0) == pytest.approx(
        0.36787944117144233, rel=1e-12
    )


def test_cor_array_input_is_elementwise():
    h = np.array([0.0, 0.25, 1.0, 4.0])
    result = Stable(alpha=1.5).cor(h)
    # h**1.5 = [0, 0.125, 1, 8], exp(-h**1.5)
    expected = np.array(
        [1.0, 0.8824969025845955, 0.36787944117144233, 0.00033546262790251185]
    )
    assert np.shape(result) == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_cor_preserves_two_dimensional_shape():
    h = np.array([[0.0, 1.0], [2.0, 3.0]])
    result = Stable(alpha=1.0).cor(h)
    # exp(-h) = [[exp(0), exp(-1)], [exp(-2), exp(-3)]]
    expected = np.array(
        [
            [1.0, 0.36787944117144233],
            [0.1353352832366127, 0.049787068367863944],
        ]
    )
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_cor_is_decreasing_and_bounded(alpha):
    result = Stable(alpha=alpha).cor(np.linspace(0.0, 5.0, 101))
    assert np.all(np.diff(result) < 0)
    assert np.all(result > 0)
    assert np.all(result <= 1)


def test_cor_is_independent_of_variance_nugget_and_dimension():
    model = Stable(dim=2, var=5.0, nugget=2.0, alpha=1.0)
    # normalized correlation: exp(-2**1) = exp(-2)
    assert model.cor(2.0) == pytest.approx(0.1353352832366127, rel=1e-12)


def test_cor_uses_normalized_distance_not_len_scale():
    model = Stable(len_scale=10.0, alpha=1.0)
    # h is already normalized by the length scale: exp(-2)
    assert model.cor(2.0) == pytest.approx(0.1353352832366127, rel=1e-12)


def test_cor_follows_updated_alpha():
    model = Stable(alpha=1.0)
    model.alpha = 2.0
    # 2**2 = 4, exp(-4)
    assert model.cor(2.0) == pytest.approx(0.01831563888873418, rel=1e-12)


def test_correlation_applies_len_scale_with_standard_rescale():
    model = Stable(len_scale=2.0, alpha=1.5)
    # s*r/l = 1*8/2 = 4, 4**1.5 = 8, exp(-8)
    assert model.correlation(8.0) == pytest.approx(
        0.00033546262790251185, rel=1e-12
    )


def test_correlation_applies_custom_rescale():
    model = Stable(len_scale=2.0, rescale=3.0, alpha=2.0)
    # s*r/l = 3*1/2 = 1.5, 1.5**2 = 2.25, exp(-2.25)
    assert model.correlation(1.0) == pytest.approx(
        0.10539922456186433, rel=1e-12
    )

# NOT SETTLED: whether the argument h of cor is r/ℓ or s·r/ℓ when a non-default rescale s is set; which normalized distance should cor expect?
