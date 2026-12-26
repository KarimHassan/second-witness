import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLSimple

# len_scale=1 and s=rescale=1 (the defaults), so h, r and s*r/l coincide.


def make_model(**kwargs):
    return TPLSimple(len_scale=1.0, **kwargs)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cor_is_one_at_origin(dim):
    model = make_model(dim=dim)
    # (1 - 0)^nu = 1
    assert model.cor(0.0) == pytest.approx(1.0)


def test_cor_default_nu_dim1_is_truncated_linear():
    model = make_model(dim=1)
    h = np.array([0.0, 0.25, 0.5, 0.9])
    # nu = (1+1)/2 = 1: 1-0=1, 1-0.25=0.75, 1-0.5=0.5, 1-0.9=0.1
    expected = np.array([1.0, 0.75, 0.5, 0.1])
    np.testing.assert_allclose(model.cor(h), expected)


def test_cor_default_nu_dim2():
    model = make_model(dim=2)
    h = np.array([0.36, 0.75])
    # nu = (2+1)/2 = 1.5
    # (1-0.36)^1.5 = 0.64^1.5 = 0.8^3 = 0.512
    # (1-0.75)^1.5 = 0.25^1.5 = 0.5^3 = 0.125
    expected = np.array([0.512, 0.125])
    np.testing.assert_allclose(model.cor(h), expected)


def test_cor_default_nu_dim3():
    model = make_model(dim=3)
    h = np.array([0.1, 0.5, 0.9])
    # nu = (3+1)/2 = 2
    # 0.9^2 = 0.81, 0.5^2 = 0.25, 0.1^2 = 0.01
    expected = np.array([0.81, 0.25, 0.01])
    np.testing.assert_allclose(model.cor(h), expected)


@pytest.mark.parametrize(
    "dim, nu, h, expected",
    [
        (1, 2.0, 0.5, 0.25),  # (1-0.5)^2 = 0.25
        (3, 3.0, 0.2, 0.512),  # (1-0.2)^3 = 0.8^3 = 0.512
        (3, 2.5, 0.75, 0.03125),  # 0.25^2.5 = 0.5^5 = 1/32
        (2, 10.0, 0.5, 0.0009765625),  # 0.5^10 = 1/1024
    ],
)
def test_cor_custom_nu(dim, nu, h, expected):
    model = make_model(dim=dim, nu=nu)
    assert model.cor(h) == pytest.approx(expected)


@pytest.mark.parametrize("dim, nu", [(1, 1.0), (2, 1.5), (3, 2.0), (3, 2.5)])
def test_cor_is_zero_at_and_beyond_support(dim, nu):
    model = make_model(dim=dim, nu=nu)
    h = np.array([1.0, 1.5, 2.0, 100.0])
    # h >= 1 lies outside the support, so every value is 0
    np.testing.assert_allclose(model.cor(h), np.zeros(4), atol=1e-15)


def test_cor_mixed_array_keeps_shape():
    model = make_model(dim=3)
    h = np.array([[0.0, 0.5], [1.0, 3.0]])
    # nu = 2: 1^2 = 1, 0.5^2 = 0.25, then 0 for h >= 1
    expected = np.array([[1.0, 0.25], [0.0, 0.0]])
    result = model.cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-15)


def test_cor_does_not_include_variance_or_nugget():
    model = make_model(dim=3, var=4.0, nugget=0.5)
    # normalized correlation: (1-0.5)^2 = 0.25, independent of var and nugget
    assert model.cor(0.5) == pytest.approx(0.25)


# LOOKS WRONG: "Other Parameters" says nu defaults to dim/2, I would expect (dim+1)/2, since the Notes say so and dim/2 lies below the stated range [(dim+1)/2, 50].
# NOT SETTLED: the argument h of cor is not defined; is it the rescaled distance s*r/len_scale, as assumed by the usual meaning of "normalized", or the raw distance r?
