import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h))


class GauModel(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h) ** 2)


class HalfModel(CovModel):
    def cor(self, h):
        return np.exp(-np.sqrt(np.abs(h)))


class OneAndHalfModel(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h) ** 1.5)


class LinearModel(CovModel):
    def cor(self, h):
        return np.maximum(1.0 - np.abs(h), 0.0)


def test_returns_scalar():
    result = ExpModel(dim=1).calc_roughness()
    assert np.ndim(result) == 0
    assert np.isfinite(result)


@pytest.mark.parametrize(
    "model_class, expected",
    [
        # u = x**0.5 = 0.01; 0.5*u/(exp(u)-1) = 0.5*0.995008 = 0.497504
        (HalfModel, 0.497504),
        # u = x = 1e-4; u/(exp(u)-1) = 1 - u/2 = 0.99995
        (ExpModel, 0.99995),
        # u = x**1.5 = 1e-6; 1.5*(1 - u/2) = 1.49999925
        (OneAndHalfModel, 1.49999925),
        # u = x**2 = 1e-8; 2*(1 - u/2) = 1.99999999
        (GauModel, 1.99999999),
    ],
)
def test_default_arguments_give_small_distance_exponent(model_class, expected):
    model = model_class(dim=1)
    assert model.calc_roughness() == pytest.approx(expected, rel=1e-2)


def test_linear_correlation_has_roughness_one():
    # 1 - cor = r, so log(1 - cor) = log(r) and the slope is 1
    model = LinearModel(dim=1)
    assert model.calc_roughness() == pytest.approx(1.0, rel=1e-6)


def test_derivative_is_evaluated_at_given_x_exponential():
    model = ExpModel(dim=1)
    # x/(exp(x)-1) at x=1: 1/(2.7182818-1) = 0.5819767
    result = model.calc_roughness(x=1.0, dx=1e-6)
    assert result == pytest.approx(0.5819767, rel=1e-4)


def test_derivative_is_evaluated_at_given_x_gaussian():
    model = GauModel(dim=1)
    # 2*x**2/(exp(x**2)-1) at x=1: 2/(2.7182818-1) = 1.1639534
    result = model.calc_roughness(x=1.0, dx=1e-6)
    assert result == pytest.approx(1.1639534, rel=1e-4)


def test_x_is_a_distance_scaled_by_len_scale():
    model = ExpModel(dim=1, len_scale=2.0)
    # h = 1/2; h/(exp(h)-1) = 0.5/(1.6487213-1) = 0.7707470
    result = model.calc_roughness(x=1.0, dx=1e-6)
    assert result == pytest.approx(0.7707470, rel=1e-4)


def test_rescale_divides_len_scale():
    model = ExpModel(dim=1, len_scale=1.0, rescale=0.5)
    # h = r*0.5/1 = 0.5; 0.5/(exp(0.5)-1) = 0.7707470
    result = model.calc_roughness(x=1.0, dx=1e-6)
    assert result == pytest.approx(0.7707470, rel=1e-4)


def test_nugget_is_ignored():
    model = ExpModel(dim=1, nugget=3.0)
    # nugget ignored: 1 - x/2 = 0.99995
    assert model.calc_roughness() == pytest.approx(0.99995, rel=1e-2)


def test_variance_does_not_change_roughness():
    model = GauModel(dim=1, var=7.5)
    # correlation is independent of var: 2/(e-1) = 1.1639534
    result = model.calc_roughness(x=1.0, dx=1e-6)
    assert result == pytest.approx(1.1639534, rel=1e-4)


def test_call_does_not_modify_model():
    model = ExpModel(dim=2, var=2.0, len_scale=3.0, nugget=0.5)
    model.calc_roughness()
    assert model.var == 2.0
    assert model.len_scale == 3.0
    assert model.nugget == 0.5

# NOT SETTLED: the finite-difference scheme (forward or central, step taken in r or in log r) is not given, so results differ when dx is not small compared with x; which scheme is intended?
