import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """Exponential correlation, cor(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-np.abs(h))


X = np.linspace(1.0, 40.0, 30)


def vario(x, var=2.0, length=10.0, nugget=0.5):
    # gamma(r) = var * (1 - exp(-r / length)) + nugget
    return var * (1.0 - np.exp(-x / length)) + nugget


def assert_params(model, var=2.0, length=10.0, nugget=0.5):
    assert model.var == pytest.approx(var, rel=1e-3)
    assert model.len_scale == pytest.approx(length, rel=1e-3)
    assert model.nugget == pytest.approx(nugget, rel=1e-3, abs=1e-4)


def test_recovers_exact_parameters_and_sets_them_in_model():
    model = Expo(dim=2)
    result = model.fit_variogram(X, vario(X))
    assert len(result) >= 3
    fit_para, pcov = result
    assert fit_para["var"] == pytest.approx(2.0, rel=1e-3)  # generating var
    assert fit_para["len_scale"] == pytest.approx(10.0, rel=1e-3)  # generating length
    assert fit_para["nugget"] == pytest.approx(0.5, rel=1e-3)  # generating nugget
    assert np.shape(pcov) == (3, 3)  # var, len_scale, nugget
    assert_params(model)


def test_return_r2_is_one_for_exact_data():
    model = Expo(dim=2)
    fit_para, pcov, r2 = model.fit_variogram(X, vario(X), return_r2=True)
    assert r2 == pytest.approx(1.0, abs=1e-5)  # zero residuals


@pytest.mark.parametrize("method", ["trf", "dogbox"])
def test_methods_recover_parameters(method):
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), method=method)
    assert_params(model)  # 2.0, 10.0, 0.5


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
def test_losses_recover_exact_parameters(loss):
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), loss=loss)
    assert_params(model)  # all losses are minimal at zero residual


@pytest.mark.parametrize(
    "init_guess",
    ["default", "current", {"len_scale": 8.0}, {"len_scale": 8.0, "default": "current"}],
)
def test_init_guess_options_recover_parameters(init_guess):
    model = Expo(dim=2, var=1.5, len_scale=7.0, nugget=0.2)
    model.fit_variogram(X, vario(X), init_guess=init_guess)
    assert_params(model)  # 2.0, 10.0, 0.5


@pytest.mark.parametrize(
    "weights", ["inv", np.linspace(1.0, 2.0, 30), lambda x: 1.0 / (1.0 + x)]
)
def test_weights_recover_exact_parameters(weights):
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), weights=weights)
    assert_params(model)  # weights do not move an exact solution


def test_inv_weights_match_callable_inverse_distance():
    y = vario(X) + 0.1 * np.sin(X)
    first = Expo(dim=2)
    second = Expo(dim=2)
    first.fit_variogram(X, y, weights="inv")
    second.fit_variogram(X, y, weights=lambda x: 1.0 / (x + 1.0))
    # 'inv' is defined as 1 / (x_data + 1)
    assert first.var == pytest.approx(second.var, rel=1e-6)
    assert first.len_scale == pytest.approx(second.len_scale, rel=1e-6)
    assert first.nugget == pytest.approx(second.nugget, rel=1e-6)


def test_larger_weight_pulls_curve_towards_point():
    y = vario(X, nugget=0.0)
    y[10] += 1.0
    weights = np.ones_like(X)
    weights[10] = 100.0
    plain = Expo(dim=2, len_scale=10.0)
    heavy = Expo(dim=2, len_scale=10.0)
    kwargs = dict(len_scale=False, nugget=False, loss="linear")
    plain.fit_variogram(X, y, **kwargs)
    heavy.fit_variogram(X, y, weights=weights, **kwargs)
    # the heavily weighted point lies above the others, so var must increase
    assert heavy.var > plain.var


@pytest.mark.parametrize(
    "name, value", [("var", 2.0), ("len_scale", 10.0), ("nugget", 0.5)]
)
def test_deselected_parameter_keeps_current_value(name, value):
    model = Expo(dim=2, **{name: value})
    model.fit_variogram(X, vario(X), **{name: False})
    assert getattr(model, name) == pytest.approx(value)  # unchanged
    assert_params(model)  # the others are fitted to the data


@pytest.mark.parametrize(
    "name, value", [("var", 2.0), ("len_scale", 10.0), ("nugget", 0.5)]
)
def test_fixed_value_is_applied(name, value):
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), **{name: value})
    assert getattr(model, name) == pytest.approx(value)  # passed value
    assert_params(model)


def test_fixed_value_is_not_fitted_even_if_data_disagree():
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), len_scale=4.0)
    assert model.len_scale == pytest.approx(4.0)  # passed value, not 10


def test_given_sill_is_met_and_parameters_recovered():
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), sill=2.5)
    assert model.var + model.nugget == pytest.approx(2.5)  # sill = var + nugget
    assert_params(model)  # 2.0 + 0.5 = 2.5


def test_given_sill_is_enforced_on_disagreeing_data():
    model = Expo(dim=2)
    model.fit_variogram(X, vario(X), sill=3.0)
    assert model.var + model.nugget == pytest.approx(3.0)  # given sill


def test_sill_false_keeps_current_sill():
    model = Expo(dim=2, var=2.2, nugget=0.8)
    model.fit_variogram(X, vario(X), sill=False)
    assert model.var + model.nugget == pytest.approx(3.0)  # 2.2 + 0.8


def test_sill_with_deselected_var_recalculates_nugget():
    model = Expo(dim=2, var=2.0)
    model.fit_variogram(X, vario(X), sill=2.5, var=False)
    assert model.var == pytest.approx(2.0)  # unchanged
    assert model.nugget == pytest.approx(0.5)  # 2.5 - 2.0
    assert model.len_scale == pytest.approx(10.0, rel=1e-3)


def test_sill_with_deselected_nugget_recalculates_var():
    model = Expo(dim=2, nugget=0.5)
    model.fit_variogram(X, vario(X), sill=2.5, nugget=False)
    assert model.nugget == pytest.approx(0.5)  # unchanged
    assert model.var == pytest.approx(2.0)  # 2.5 - 0.5
    assert model.len_scale == pytest.approx(10.0, rel=1e-3)


@pytest.mark.parametrize("name", ["var", "nugget"])
def test_deselected_parameter_above_sill_raises(name):
    model = Expo(dim=2, **{name: 3.0})
    with pytest.raises(ValueError):
        model.fit_variogram(X, vario(X), sill=2.5, **{name: False})  # 3.0 > 2.5


def directional_data():
    # axis 0: length 10; axis 1: length 10 * 0.5 = 5
    return np.array([vario(X, length=10.0), vario(X, length=5.0)])


def test_directional_data_estimates_anisotropy():
    model = Expo(dim=2)
    model.fit_variogram(X, directional_data())
    assert_params(model)  # main axis: 2.0, 10.0, 0.5
    assert model.anis[0] == pytest.approx(0.5, rel=1e-3)  # 5 / 10


def test_anis_false_keeps_current_anisotropy():
    model = Expo(dim=2, anis=0.8)
    model.fit_variogram(X, directional_data(), anis=False)
    assert model.anis[0] == pytest.approx(0.8)  # unchanged


def test_fixed_anis_value_is_applied():
    model = Expo(dim=2)
    model.fit_variogram(X, directional_data(), anis=0.5)
    assert model.anis[0] == pytest.approx(0.5)  # passed value
    assert_params(model)


# LOOKS WRONG: loss lists 'linear' as "(default)" and also says "Default: 'soft_l1'", I would expect a single default (soft_l1, as in the signature), because both cannot hold.
# LOOKS WRONG: sill says a variance bigger than the sill sets nugget to its lower bound and var to the partial sill, but also that a deselected var above the sill raises ValueError, I would expect the first rule to state when it applies, because the two seem to conflict.

# NOT SETTLED: weights have no stated formula in the objective; do they multiply the residuals, the squared residuals, or act as inverse standard deviations?
# NOT SETTLED: r2_score has no stated formula; is it weighted, and how is it computed for several directional variograms?
