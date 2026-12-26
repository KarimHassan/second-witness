"""Tests for Normalizer.fit.

The base class has no free parameters, so small subclasses are used here.
They rely on the gstools subclass hooks ``default_parameter``, ``_normalize``,
``_denormalize`` and ``_derivative``.
"""

import numpy as np
import pytest
from scipy.stats import norm

from gstools.normalizer.base import Normalizer


class Power(Normalizer):
    """One parameter: y = (x**lmbda - 1) / lmbda, log(x) for lmbda = 0."""

    default_parameter = {"lmbda": 1.0}

    def _normalize(self, data):
        if self.lmbda == 0:
            return np.log(data)
        return np.expm1(self.lmbda * np.log(data)) / self.lmbda

    def _denormalize(self, data):
        if self.lmbda == 0:
            return np.exp(data)
        return (1 + self.lmbda * data) ** (1 / self.lmbda)

    def _derivative(self, data):
        return np.power(data, self.lmbda - 1)


class SinhArcsinh(Normalizer):
    """Two parameters: y = sinh(delta * arcsinh(x) - eps)."""

    default_parameter = {"eps": 0.0, "delta": 1.0}

    def _normalize(self, data):
        return np.sinh(self.delta * np.arcsinh(data) - self.eps)

    def _denormalize(self, data):
        return np.sinh((np.arcsinh(data) + self.eps) / self.delta)

    def _derivative(self, data):
        inner = self.delta * np.arcsinh(data) - self.eps
        return self.delta * np.cosh(inner) / np.sqrt(1 + np.square(data))


def normal_scores(n=201):
    """Deterministic, symmetric standard normal sample."""
    return norm.ppf((np.arange(n) + 0.5) / n)


def lognormal_data():
    return np.exp(normal_scores())


def skewed_data():
    # inverse of SinhArcsinh with eps=0.5, delta=1.5 applied to normal scores
    return np.sinh((np.arcsinh(normal_scores()) + 0.5) / 1.5)


def gamma_like_data():
    # squares of positive numbers, the power optimum is not trivially 0 or 1
    return (normal_scores() + 4.0) ** 2


def best_on_grid(cls, data, name, grid, **fixed):
    values = [
        cls(**{name: value}, **fixed).loglikelihood(data) for value in grid
    ]
    index = int(np.argmax(values))
    return grid[index], values[index]


def test_subclass_setup_is_used_by_public_methods():
    data = np.array([1.0, 4.0, 9.0])
    # (x**0.5 - 1) / 0.5: (1-1)/0.5=0, (2-1)/0.5=2, (3-1)/0.5=4
    np.testing.assert_allclose(
        Power(lmbda=0.5).normalize(data), [0.0, 2.0, 4.0]
    )


def test_base_class_without_parameters_returns_empty_dict():
    result = Normalizer().fit(normal_scores())
    # no parameters exist, so there are no optimal parameters to name
    assert result == {}


def test_returns_dict_keyed_by_parameter_name():
    result = Power().fit(lognormal_data())
    assert isinstance(result, dict)
    assert set(result) == {"lmbda"}


def test_lognormal_data_gives_zero_power():
    result = Power().fit(lognormal_data())
    # log(x) = z is symmetric: d/dlmbda loglik at 0
    # = -n*cov(z, z**2)/(2*var(z)) + sum(z) = 0 + 0 = 0, so lmbda = 0
    assert result["lmbda"] == pytest.approx(0.0, abs=1e-3)


def test_fit_sets_parameter_on_instance():
    normalizer = Power()
    result = normalizer.fit(gamma_like_data())
    assert normalizer.lmbda == pytest.approx(result["lmbda"])


def test_one_parameter_fit_maximizes_loglikelihood():
    data = gamma_like_data()
    result = Power().fit(data)
    grid = np.linspace(-1.0, 2.0, 3001)  # step 0.001
    best, best_value = best_on_grid(Power, data, "lmbda", grid)
    assert result["lmbda"] == pytest.approx(best, abs=2e-3)
    assert Power(**result).loglikelihood(data) >= best_value - 1e-5


def test_fit_accepts_list_input():
    data = gamma_like_data()
    from_list = Power().fit(data.tolist())
    from_array = Power().fit(data)
    assert from_list["lmbda"] == pytest.approx(from_array["lmbda"], abs=1e-6)


def test_fit_does_not_modify_data():
    data = gamma_like_data()
    original = data.copy()
    Power().fit(data)
    np.testing.assert_array_equal(data, original)


def test_constructor_data_fits_parameters():
    normalizer = Power(data=lognormal_data())
    # same symmetry argument as above: optimum is lmbda = 0
    assert normalizer.lmbda == pytest.approx(0.0, abs=1e-3)


def test_two_parameter_fit_returns_both_names_and_sets_them():
    normalizer = SinhArcsinh()
    result = normalizer.fit(skewed_data())
    assert set(result) == {"eps", "delta"}
    assert normalizer.eps == pytest.approx(result["eps"])
    assert normalizer.delta == pytest.approx(result["delta"])


def test_two_parameter_fit_is_local_maximum():
    data = skewed_data()
    result = SinhArcsinh().fit(data)
    best_value = SinhArcsinh(**result).loglikelihood(data)
    for d_eps in (-0.02, 0.0, 0.02):
        for d_delta in (-0.02, 0.0, 0.02):
            other = SinhArcsinh(
                eps=result["eps"] + d_eps, delta=result["delta"] + d_delta
            )
            assert other.loglikelihood(data) <= best_value + 1e-6


def test_two_parameter_fit_symmetric_data_gives_zero_skew():
    result = SinhArcsinh(eps=0.4).fit(normal_scores())
    # data symmetric about 0: loglik(eps, delta) = loglik(-eps, delta),
    # so the single optimum has eps = -eps = 0
    assert result["eps"] == pytest.approx(0.0, abs=1e-3)


def test_skip_keeps_parameter_fixed_and_optimizes_the_other():
    data = skewed_data()
    normalizer = SinhArcsinh(eps=0.2)
    result = normalizer.fit(data, skip=["eps"])
    # eps was skipped, so it stays at 0.2
    assert normalizer.eps == 0.2
    assert result.get("eps", 0.2) == 0.2
    grid = np.linspace(0.5, 2.5, 2001)  # step 0.001
    best, _ = best_on_grid(SinhArcsinh, data, "delta", grid, eps=0.2)
    assert result["delta"] == pytest.approx(best, abs=2e-3)
    assert normalizer.delta == pytest.approx(result["delta"])


def test_kwargs_reach_minimize_scalar():
    result = Power().fit(
        lognormal_data(), method="bounded", bounds=(0.5, 1.5)
    )
    # unconstrained optimum is 0, so on [0.5, 1.5] the best is the lower end 0.5
    assert result["lmbda"] == pytest.approx(0.5, abs=1e-3)


def test_kwargs_reach_minimize():
    result = SinhArcsinh(eps=1.0).fit(
        normal_scores(),
        method="L-BFGS-B",
        bounds=((0.5, 1.5), (0.5, 2.0)),
    )
    # unconstrained optimum has eps = 0, so eps in [0.5, 1.5] ends at 0.5
    assert result["eps"] == pytest.approx(0.5, abs=1e-3)


# NOT SETTLED: the return value with `skip` could list all parameters or only the fitted ones; should skipped parameters appear in the returned dict?
# NOT SETTLED: "only one parameter present" could count all parameters or only those left after `skip`; which decides whether kwargs go to minimize_scalar or minimize?
