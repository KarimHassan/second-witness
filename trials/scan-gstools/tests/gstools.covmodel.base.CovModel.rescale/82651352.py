import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """Exponential model that relies on the inherited default rescale."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class ExpoRescaled(CovModel):
    """Exponential model that sets its own default rescale factor."""

    def default_rescale(self):
        return 3.0

    def cor(self, h):
        return np.exp(-np.abs(h))


@pytest.mark.parametrize("factor", [0.25, 1.0, 2.0, 7.5])
def test_explicit_rescale_is_returned(factor):
    model = Expo(dim=2, len_scale=10.0, rescale=factor)
    # the documented rescale factor is the one that was passed in
    assert model.rescale == pytest.approx(factor)


def test_integer_rescale_is_returned_as_float():
    model = Expo(rescale=2)
    assert isinstance(model.rescale, float)
    # 2 as a float = 2.0
    assert model.rescale == pytest.approx(2.0)


def test_model_specific_default_is_used():
    model = ExpoRescaled(len_scale=6.0)
    # default_rescale() of this model = 3.0
    assert model.rescale == pytest.approx(3.0)
    # 6.0 / 3.0 = 2.0
    assert model.len_rescaled == pytest.approx(2.0)


def test_none_selects_model_specific_default():
    model = ExpoRescaled(rescale=None)
    # None means: use default_rescale() = 3.0
    assert model.rescale == pytest.approx(3.0)


def test_explicit_rescale_overrides_model_default():
    model = ExpoRescaled(len_scale=10.0, rescale=5.0)
    # explicit 5.0 replaces the default 3.0
    assert model.rescale == pytest.approx(5.0)
    # 10.0 / 5.0 = 2.0
    assert model.len_rescaled == pytest.approx(2.0)


def test_rescale_divides_length_scale():
    model = Expo(len_scale=12.0, rescale=4.0)
    # rescale does not change the main length scale itself
    assert model.len_scale == pytest.approx(12.0)
    # 12.0 / 4.0 = 3.0
    assert model.len_rescaled == pytest.approx(3.0)


def test_rescale_below_one_stretches_length_scale():
    model = Expo(len_scale=3.0, rescale=0.5)
    # 3.0 / 0.5 = 6.0
    assert model.len_rescaled == pytest.approx(6.0)


def test_rescale_acts_on_correlation():
    model = Expo(len_scale=10.0, rescale=2.0)
    r = np.array([0.0, 2.5, 5.0, 10.0])
    # len_rescaled = 10 / 2 = 5, so h = r / 5 = [0, 0.5, 1, 2]
    expected = np.exp(-np.array([0.0, 0.5, 1.0, 2.0]))
    np.testing.assert_allclose(model.correlation(r), expected)


def test_rescale_is_unchanged_by_new_length_scale():
    model = Expo(len_scale=10.0, rescale=2.0)
    model.len_scale = 30.0
    assert model.rescale == pytest.approx(2.0)
    # 30.0 / 2.0 = 15.0
    assert model.len_rescaled == pytest.approx(15.0)


def test_rescale_with_anisotropy():
    model = Expo(dim=3, len_scale=[8.0, 4.0, 2.0], rescale=2.0)
    assert model.rescale == pytest.approx(2.0)
    # main length scale 8.0 / 2.0 = 4.0
    assert model.len_rescaled == pytest.approx(4.0)
    # e_y = 4 / 8 = 0.5, e_z = 2 / 8 = 0.25
    np.testing.assert_allclose(model.anis, [0.5, 0.25])


def test_rescale_with_integral_scale():
    model = Expo(integral_scale=5.0, rescale=2.0)
    assert model.rescale == pytest.approx(2.0)
    # integral of exp(-r * 2 / len_scale) = len_scale / 2 = 5, so len_scale = 10
    assert model.len_scale == pytest.approx(10.0, rel=1e-5)
    # 10 / 2 = 5
    assert model.len_rescaled == pytest.approx(5.0, rel=1e-5)


# NOT SETTLED: the rescale factor of a subclass that does not override default_rescale() is not stated, so what should the base class default be?
