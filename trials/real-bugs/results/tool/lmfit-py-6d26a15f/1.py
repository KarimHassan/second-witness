import contextlib

import numpy as np
import pytest

from lmfit import Parameters
from lmfit.minimizer import Minimizer, MinimizerResult

X = np.arange(5.0)  # [0, 1, 2, 3, 4]
Y = 2.0 * X + 1.0  # [1, 3, 5, 7, 9]
DATA = np.array([1.0, 2.0, 6.0])


def line_params():
    p = Parameters()
    p.add("a", value=0.5)
    p.add("b", value=0.5)
    return p


def line_resid(p, x, y):
    return p["a"].value * x + p["b"].value - y


def const_params(value=0.5, **kws):
    p = Parameters()
    p.add("c", value=value, **kws)
    return p


def const_resid(p):
    return p["c"].value - DATA


@pytest.mark.parametrize(
    "method",
    ["Nelder-Mead", "L-BFGS-B", "Powell", "CG", "COBYLA", "COBYQA",
     "BFGS", "TNC", "SLSQP", "trust-constr"],
)
def test_methods_recover_exact_line(method):
    mini = Minimizer(line_resid, line_params(), fcn_args=(X, Y))
    result = mini.scalar_minimize(method=method)
    assert isinstance(result, MinimizerResult)
    # data is exactly y = 2*x + 1, so a = 2 and b = 1
    assert result.params["a"].value == pytest.approx(2.0, abs=1e-2)
    assert result.params["b"].value == pytest.approx(1.0, abs=1e-2)


def test_array_return_is_reduced_by_sum_of_squares():
    result = Minimizer(const_resid, const_params()).scalar_minimize()
    # sum of squares is minimized by the mean: (1 + 2 + 6) / 3 = 3
    assert result.params["c"].value == pytest.approx(3.0, abs=1e-4)


def test_scalar_return_is_minimized():
    def objective(p):
        return (p["a"].value - 3.0) ** 2 + (p["b"].value + 1.0) ** 2

    result = Minimizer(objective, line_params()).scalar_minimize()
    # both squares vanish at a = 3, b = -1
    assert result.params["a"].value == pytest.approx(3.0, abs=1e-4)
    assert result.params["b"].value == pytest.approx(-1.0, abs=1e-4)


def record_run(**kws):
    seen = []

    def objective(p):
        seen.append((p["a"].value, p["b"].value))
        return line_resid(p, X, Y)

    Minimizer(objective, line_params()).scalar_minimize(**kws)
    return np.array(seen)


def test_default_method_is_nelder_mead():
    default = record_run()
    explicit = record_run(method="Nelder-Mead")
    assert default.shape == explicit.shape
    np.testing.assert_allclose(default, explicit)


def test_default_tol_is_1e_minus_7():
    default = record_run()
    explicit = record_run(tol=1.0e-7)
    assert default.shape == explicit.shape
    np.testing.assert_allclose(default, explicit)


def test_params_argument_is_starting_point():
    seen = []

    def objective(p):
        seen.append(p["c"].value)
        return const_resid(p)

    mini = Minimizer(objective, const_params(0.5))
    result = mini.scalar_minimize(params=const_params(7.0))
    # first evaluation is at the supplied start, 7
    assert seen[0] == pytest.approx(7.0)
    # mean of data: 9 / 3 = 3
    assert result.params["c"].value == pytest.approx(3.0, abs=1e-4)


@pytest.mark.parametrize("method", ["Nelder-Mead", "L-BFGS-B", "Powell", "BFGS"])
def test_bounds_are_respected(method):
    seen = []

    def objective(p):
        seen.append(p["c"].value)
        return const_resid(p)

    params = const_params(0.5, min=0.0, max=1.5)
    result = Minimizer(objective, params).scalar_minimize(method=method)
    # unconstrained optimum 3 lies above max, so the answer is 1.5
    assert result.params["c"].value == pytest.approx(1.5, abs=1e-2)
    assert min(seen) >= 0.0 - 1e-12
    assert max(seen) <= 1.5 + 1e-12


def test_constraint_expression_is_respected():
    params = Parameters()
    params.add("a", value=0.5)
    params.add("b", expr="2*a")

    def objective(p):
        return np.array([p["a"].value - 1.0, p["b"].value - 4.0])

    result = Minimizer(objective, params).scalar_minimize()
    # d/da [(a-1)^2 + (2a-4)^2] = 10a - 18 = 0, so a = 1.8 and b = 3.6
    assert result.params["a"].value == pytest.approx(1.8, abs=1e-4)
    assert result.params["b"].value == pytest.approx(3.6, abs=1e-4)


def test_fixed_parameter_is_not_varied():
    params = Parameters()
    params.add("a", value=0.5)
    params.add("b", value=5.0, vary=False)

    def objective(p, total=0.0):
        return np.array([p["a"].value + p["b"].value - total])

    mini = Minimizer(objective, params, fcn_kws={"total": 8.0})
    result = mini.scalar_minimize()
    assert result.params["b"].value == 5.0
    # a = 8 - 5 = 3
    assert result.params["a"].value == pytest.approx(3.0, abs=1e-4)


def test_callable_reduce_fcn_is_used():
    mini = Minimizer(const_resid, const_params(),
                     reduce_fcn=lambda r: np.abs(r).sum())
    result = mini.scalar_minimize()
    # sum of absolute deviations is minimized by the median of [1, 2, 6] = 2
    assert result.params["c"].value == pytest.approx(2.0, abs=1e-4)


def test_neglogcauchy_reduce_fcn():
    mini = Minimizer(const_resid, const_params(1.5), reduce_fcn="neglogcauchy")
    result = mini.scalar_minimize()
    # grid search of -sum(log(1/(pi*(1+r^2)))) with r = c - data
    grid = np.linspace(0.0, 7.0, 70001)
    r = grid[:, None] - DATA
    cost = -np.log(1.0 / (np.pi * (1.0 + r * r))).sum(axis=1)
    expected = grid[np.argmin(cost)]
    assert result.params["c"].value == pytest.approx(expected, abs=1e-3)


def test_differential_evolution_finds_minimum():
    params = const_params(0.5, min=-10.0, max=10.0)
    result = Minimizer(const_resid, params).scalar_minimize(
        method="differential_evolution", seed=1)
    # mean of data: 9 / 3 = 3
    assert result.params["c"].value == pytest.approx(3.0, abs=1e-3)


def test_differential_evolution_requires_finite_bounds():
    mini = Minimizer(const_resid, const_params())
    with pytest.raises(Exception):
        mini.scalar_minimize(method="differential_evolution")


def count_noisy_calls(**kws):
    calls = []
    rng = np.random.default_rng(0)

    def objective(p):
        calls.append(1)
        return rng.random()

    mini = Minimizer(objective, const_params())
    # behaviour on reaching the limit is not documented; only count calls
    with contextlib.suppress(Exception):
        mini.scalar_minimize(**kws)
    return len(calls)


def test_explicit_max_nfev_limits_evaluations():
    n = count_noisy_calls(max_nfev=10)
    # limit 10, with slack of 2 for bookkeeping evaluations
    assert 0 < n <= 12


def test_default_max_nfev_limits_evaluations():
    n = count_noisy_calls()
    # 2000 * (1 + 1) = 4000, with slack of 2 for bookkeeping evaluations
    assert 0 < n <= 4002


# LOOKS WRONG: non-finite objective values are said to raise ValueError; I would expect this only for nan_policy='raise', since 'propagate' and 'omit' are documented to handle them differently.
# LOOKS WRONG: an array return is said to be reduced by its sum of squares; I would expect this only when reduce_fcn is None, since reduce_fcn replaces that reduction.
# LOOKS WRONG: 'differential_evolution' is listed under methods supported by scipy.optimize.minimize; I would expect it to be described separately, since it is scipy.optimize.differential_evolution.

# NOT SETTLED: reaching max_nfev could raise or return a result marked as aborted; which should the caller expect?
# NOT SETTLED: the goodness-of-fit statistics have no stated formulas; when reduce_fcn is set, are they computed from the raw residual or from the reduced value?
