import numpy as np
import pytest

from gstools.covmodel.models import Gaussian

# The documented variogram is var * (1 - exp(-(s*r/len_scale)**2)) + nugget,
# so the normalized correlation is a Gaussian, exp(-(c*h)**2).
# The documentation of cor does not say whether h already contains s,
# so these tests hold for both c = 1 and c = s = sqrt(pi)/2.

H = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0])


def test_cor_is_one_at_zero():
    # exp(-(c*0)**2) = exp(0) = 1
    assert Gaussian().cor(0.0) == pytest.approx(1.0)


def test_cor_scale_is_one_of_the_documented_readings():
    # h = s*r/len_scale: cor(1) = exp(-1)
    # h = r/len_scale:   cor(1) = exp(-(sqrt(pi)/2)**2) = exp(-pi/4)
    value = float(Gaussian().cor(1.0))
    assert np.isclose(value, np.exp(-1.0)) or np.isclose(value, np.exp(-np.pi / 4))


def test_cor_has_gaussian_shape():
    model = Gaussian()
    # -log(cor(h)) = c**2 * h**2, so -log(cor(h)) = h**2 * (-log(cor(1)))
    c_squared = -np.log(model.cor(1.0))
    # expected: exp(-c**2 * h**2)
    expected = np.exp(-c_squared * H**2)
    np.testing.assert_allclose(model.cor(H), expected, rtol=1e-12)


def test_cor_doubling_distance_gives_fourth_power():
    model = Gaussian()
    h = np.array([0.2, 0.7, 1.3])
    # exp(-(c*2h)**2) = exp(-4*(c*h)**2) = cor(h)**4
    np.testing.assert_allclose(model.cor(2 * h), model.cor(h) ** 4, rtol=1e-12)


def test_cor_is_strictly_decreasing_and_positive():
    values = Gaussian().cor(H)
    # exp(-(c*h)**2) decreases for h >= 0 and never reaches zero here
    assert np.all(np.diff(values) < 0)
    assert np.all(values > 0)


def test_cor_vanishes_far_away():
    # smallest c**2 is pi/4: exp(-pi/4 * 100) is about 8e-35
    assert Gaussian().cor(10.0) == pytest.approx(0.0, abs=1e-30)


def test_cor_array_matches_scalar_evaluation():
    model = Gaussian()
    h = H[:6].reshape(2, 3)
    result = model.cor(h)
    assert np.shape(result) == (2, 3)
    # each element is the function of the corresponding scalar
    expected = np.array([[model.cor(float(x)) for x in row] for row in h])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"var": 4.0},
        {"len_scale": 7.5},
        {"nugget": 0.8},
        {"dim": 1},
        {"dim": 2},
    ],
)
def test_cor_is_independent_of_model_parameters(kwargs):
    # normalized: h is already scaled, and var and nugget do not enter
    np.testing.assert_allclose(
        Gaussian(**kwargs).cor(H), Gaussian().cor(H), rtol=1e-12
    )


# NOT SETTLED: the argument of cor, since "normalized" allows h = r/len_scale (cor = exp(-(s*h)**2)) or h = s*r/len_scale (cor = exp(-h**2)); does h already include the rescale factor s?
