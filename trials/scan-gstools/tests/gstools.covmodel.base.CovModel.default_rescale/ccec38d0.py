import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exponential(CovModel):
    """Minimal concrete model that keeps the inherited default_rescale."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


class Rescaled(Exponential):
    """Model that sets its own default rescaling factor."""

    def default_rescale(self):
        return 4.0


def test_default_rescale_is_a_usable_divisor():
    factor = Exponential().default_rescale()
    assert np.isscalar(factor)
    assert np.isfinite(factor)
    # it divides a positive length scale into a positive rescaled length scale
    assert factor > 0


def test_default_rescale_is_used_when_rescale_is_none():
    model = Exponential(len_scale=2.0)
    assert model.rescale == pytest.approx(model.default_rescale())
    # len_rescaled = len_scale / factor = 2.0 / default factor
    assert model.len_rescaled == pytest.approx(2.0 / model.default_rescale())


def test_default_rescale_is_repeatable_and_does_not_modify_model():
    model = Exponential(len_scale=2.0, rescale=5.0)
    first = model.default_rescale()
    second = model.default_rescale()
    assert first == second
    assert model.rescale == pytest.approx(5.0)
    assert model.len_scale == pytest.approx(2.0)
    # len_rescaled = 2.0 / 5.0 = 0.4
    assert model.len_rescaled == pytest.approx(0.4)


def test_default_rescale_is_not_replaced_by_user_rescale():
    default = Exponential().default_rescale()
    custom = Exponential(rescale=default + 3.0)
    # the default stays the default, whatever factor the user passed
    assert custom.default_rescale() == pytest.approx(default)
    assert custom.rescale == pytest.approx(default + 3.0)


def test_model_specific_default_rescale_is_applied():
    model = Rescaled(len_scale=2.0)
    assert model.rescale == pytest.approx(4.0)
    # len_rescaled = 2.0 / 4.0 = 0.5
    assert model.len_rescaled == pytest.approx(0.5)
    # the main length scale itself is not changed
    assert model.len_scale == pytest.approx(2.0)


def test_explicit_rescale_takes_precedence_over_model_default():
    model = Rescaled(len_scale=2.0, rescale=5.0)
    assert model.rescale == pytest.approx(5.0)
    # len_rescaled = 2.0 / 5.0 = 0.4
    assert model.len_rescaled == pytest.approx(0.4)


# NOT SETTLED: "Provide default rescaling factor" gives no value for the base class, so it is not tested; what number should CovModel.default_rescale return (for example 1.0, meaning no rescaling)?
