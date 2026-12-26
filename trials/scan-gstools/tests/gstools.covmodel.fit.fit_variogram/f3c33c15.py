import numpy as np
import pytest

from gstools import Exponential
from gstools.covmodel.fit import fit_variogram

X = np.linspace(1.0, 50.0, 40)
VAR, LEN, NUG = 2.0, 10.0, 0.5


def make_data():
    return Exponential(dim=2, var=VAR, len_scale=LEN, nugget=NUG).variogram(X)


def assert_truth(model):
    assert model.var == pytest.approx(VAR, rel=1e-3)  # generating var = 2
    assert model.len_scale == pytest.approx(LEN, rel=1e-3)  # generating len = 10
    assert model.nugget == pytest.approx(NUG, rel=1e-3)  # generating nugget = 0.5


def test_recovers_parameters_and_returns_two_items():
    model = Exponential(dim=2)
    result = fit_variogram(model, X, make_data())
    assert len(result) == 2  # fit_para, pcov
    para, pcov = result
    assert_truth(model)
    assert para["var"] == pytest.approx(model.var)  # set in model
    assert para["len_scale"] == pytest.approx(model.len_scale)
    assert para["nugget"] == pytest.approx(model.nugget)
    assert np.shape(pcov) == (3, 3)  # var, len_scale, nugget fitted


def test_return_r2_of_exact_fit():
    result = fit_variogram(Exponential(dim=2), X, make_data(), return_r2=True)
    assert len(result) == 3  # fit_para, pcov, r2
    assert result[2] == pytest.approx(1.0, abs=1e-5)  # zero residuals -> 1


@pytest.mark.parametrize("method", ["trf", "dogbox"])
@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
def test_methods_and_losses_recover_exact_data(method, loss):
    model = Exponential(dim=2)
    fit_variogram(
        model, X, make_data(), method=method, loss=loss, init_guess="default"
    )
    assert_truth(model)


def test_callable_loss():
    def soft_l1(z):
        # rho = 2((1+z)^0.5 - 1), rho' = (1+z)^-0.5, rho'' = -0.5 (1+z)^-1.5
        return np.array(
            [2 * ((1 + z) ** 0.5 - 1), (1 + z) ** -0.5, -0.5 * (1 + z) ** -1.5]
        )

    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), loss=soft_l1)
    assert_truth(model)


def test_init_guess_current():
    model = Exponential(dim=2, var=1.8, len_scale=9.0, nugget=0.4)
    fit_variogram(model, X, make_data(), init_guess="current")
    assert_truth(model)


def test_init_guess_dict():
    model = Exponential(dim=2)
    fit_variogram(
        model, X, make_data(), init_guess={"len_scale": 8.0, "default": "current"}
    )
    assert_truth(model)


def test_curve_fit_kwargs_and_max_eval():
    model = Exponential(dim=2)
    fit_variogram(
        model, X, make_data(), max_eval=1000, curve_fit_kwargs={"ftol": 1e-10}
    )
    assert_truth(model)


def test_deselected_parameter_keeps_current_value():
    model = Exponential(dim=2, nugget=0.5)
    para, pcov = fit_variogram(model, X, make_data(), nugget=False)
    assert model.nugget == pytest.approx(0.5)  # unchanged current value
    assert_truth(model)
    assert np.shape(pcov) == (2, 2)  # only var and len_scale fitted


def test_fixed_parameter_value_is_applied():
    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), len_scale=7.0)
    assert model.len_scale == pytest.approx(7.0)  # given value


def test_bounds_are_respected():
    model = Exponential(dim=2)
    model.set_arg_bounds(var=[0.0, 1.0])
    fit_variogram(model, X, make_data())
    assert 0.0 <= model.var <= 1.0  # data var 2 lies outside bounds


def test_fixed_sill_consistent_with_data():
    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), sill=2.5)  # 2 + 0.5
    assert_truth(model)


def test_fixed_sill_differing_from_data():
    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), sill=3.0)
    assert model.var + model.nugget == pytest.approx(3.0)  # sill = var + nugget


def test_sill_false_uses_current_sill():
    model = Exponential(dim=2, var=2.5, nugget=0.5)
    fit_variogram(model, X, make_data(), sill=False)
    assert model.var + model.nugget == pytest.approx(3.0)  # 2.5 + 0.5


def test_sill_with_fixed_var():
    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), sill=3.0, var=2.0)
    assert model.var == pytest.approx(2.0)  # given value
    assert model.nugget == pytest.approx(1.0)  # 3 - 2


def test_sill_with_fixed_nugget():
    model = Exponential(dim=2)
    fit_variogram(model, X, make_data(), sill=3.0, nugget=0.5)
    assert model.nugget == pytest.approx(0.5)  # given value
    assert model.var == pytest.approx(2.5)  # 3 - 0.5


@pytest.mark.parametrize("fixed", [{"var": 5.0}, {"nugget": 5.0}])
def test_fixed_value_above_sill_raises(fixed):
    with pytest.raises(ValueError):
        fit_variogram(Exponential(dim=2), X, make_data(), sill=3.0, **fixed)


@pytest.mark.parametrize(
    "weights",
    [np.r_[np.ones(39), 1e-8], lambda x: np.where(x < 50.0, 1.0, 1e-8)],
)
def test_weights_suppress_outlier(weights):
    y = make_data()
    y[-1] += 20.0  # outlier at x = 50, given almost no weight
    model = Exponential(dim=2)
    fit_variogram(model, X, y, weights=weights, loss="linear")
    assert_truth(model)


def test_inv_weights_match_explicit_weights():
    y = make_data() + 0.1 * np.sin(X)
    inv_model, arr_model = Exponential(dim=2), Exponential(dim=2)
    fit_variogram(inv_model, X, y, weights="inv")
    fit_variogram(arr_model, X, y, weights=1.0 / (X + 1.0))  # 1 / (x + 1)
    assert inv_model.var == pytest.approx(arr_model.var, rel=1e-6)
    assert inv_model.len_scale == pytest.approx(arr_model.len_scale, rel=1e-6)
    assert inv_model.nugget == pytest.approx(arr_model.nugget, rel=1e-6)


def directional_data():
    truth = Exponential(dim=2, var=VAR, len_scale=LEN, nugget=NUG, anis=0.5)
    return np.array([truth.vario_axis(X, axis=0), truth.vario_axis(X, axis=1)])


def test_directional_fit_estimates_anisotropy():
    model = Exponential(dim=2)
    fit_variogram(model, X, directional_data())
    assert_truth(model)
    assert model.anis[0] == pytest.approx(0.5, rel=1e-3)  # generating ratio


def test_directional_anis_false_keeps_ratio():
    model = Exponential(dim=2, anis=0.8)
    fit_variogram(model, X, directional_data(), anis=False)
    assert model.anis[0] == pytest.approx(0.8)  # current ratio


def test_directional_anis_fixed_value():
    model = Exponential(dim=2)
    fit_variogram(model, X, directional_data(), anis=0.7)
    assert model.anis[0] == pytest.approx(0.7)  # given ratio


# LOOKS WRONG: loss list calls 'linear' the default, I would expect 'soft_l1' to be marked, since the signature and the closing "Default: 'soft_l1'" both say so.
# LOOKS WRONG: "nugget will be recalculated" when variance or nugget is not selected, I would expect var to be recalculated when nugget is fixed, since a deselected nugget should not change.
# NOT SETTLED: the r2 score has no formula, so are residuals weighted, and are directional variograms pooled or scored separately?
# NOT SETTLED: does fit_para include deselected or fixed parameters, or only the fitted ones?
