import numpy as np
import pytest
from lmfit import Parameters
from lmfit.minimizer import Minimizer


def make_params(**values):
    params = Parameters()
    for name, value in values.items():
        params.add(name, value=value)
    return params


def three_points(params):
    x = params['x'].value
    return np.array([x - 1.0, x - 2.0, x - 6.0])


def line_residual(params, x, y=None):
    return params['a'].value * x + params['b'].value - y


# Quadratic (x-3)^2 + 2*(y+1)^2, minimum at (3, -1)
def quadratic(params):
    return (params['x'].value - 3.0)**2 + 2.0 * (params['y'].value + 1.0)**2


def quadratic_jac(v):
    # d/dx = 2(x-3), d/dy = 4(y+1)
    return np.array([2.0 * (v[0] - 3.0), 4.0 * (v[1] + 1.0)])


def quadratic_hess(v):
    return np.array([[2.0, 0.0], [0.0, 4.0]])


@pytest.mark.parametrize('method', [
    'Nelder-Mead', 'L-BFGS-B', 'Powell', 'CG', 'COBYLA', 'BFGS', 'TNC',
    'trust-constr', 'SLSQP'])
def test_methods_find_quadratic_minimum(method):
    mini = Minimizer(quadratic, make_params(x=0.0, y=0.0))
    result = mini.scalar_minimize(method=method)
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-2)
    assert result.params['y'].value == pytest.approx(-1.0, abs=1e-2)


def test_cobyqa_finds_quadratic_minimum():
    scipy_optimize = pytest.importorskip('scipy.optimize')
    if not hasattr(scipy_optimize, 'show_options'):
        pytest.skip('scipy.optimize is incomplete')
    import scipy
    if tuple(int(v) for v in scipy.__version__.split('.')[:2]) < (1, 14):
        pytest.skip('COBYQA needs scipy 1.14 or later')
    mini = Minimizer(quadratic, make_params(x=0.0, y=0.0))
    result = mini.scalar_minimize(method='COBYQA')
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-2)
    assert result.params['y'].value == pytest.approx(-1.0, abs=1e-2)


@pytest.mark.parametrize('method', [
    'Newton-CG', 'trust-ncg', 'trust-exact', 'trust-krylov', 'dogleg'])
def test_derivative_methods_find_quadratic_minimum(method):
    mini = Minimizer(quadratic, make_params(x=0.0, y=0.0))
    result = mini.scalar_minimize(method=method, jac=quadratic_jac,
                                  hess=quadratic_hess)
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-2)
    assert result.params['y'].value == pytest.approx(-1.0, abs=1e-2)


def test_differential_evolution_with_finite_bounds():
    params = Parameters()
    params.add('x', value=0.0, min=-10.0, max=10.0)
    params.add('y', value=0.0, min=-10.0, max=10.0)
    result = Minimizer(quadratic, params).scalar_minimize(
        method='differential_evolution', seed=1)
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-2)
    assert result.params['y'].value == pytest.approx(-1.0, abs=1e-2)


def test_differential_evolution_requires_finite_bounds():
    mini = Minimizer(quadratic, make_params(x=0.0, y=0.0))
    with pytest.raises(Exception):
        mini.scalar_minimize(method='differential_evolution')


def test_default_method_is_nelder_mead():
    default = Minimizer(three_points, make_params(x=10.0)).scalar_minimize()
    explicit = Minimizer(three_points, make_params(x=10.0)).scalar_minimize(
        method='Nelder-Mead')
    assert default.nfev == explicit.nfev
    assert default.params['x'].value == explicit.params['x'].value


def test_default_tol_is_1e_minus_7():
    default = Minimizer(three_points, make_params(x=10.0)).scalar_minimize()
    explicit = Minimizer(three_points, make_params(x=10.0)).scalar_minimize(
        tol=1.0e-7)
    assert default.nfev == explicit.nfev
    assert default.params['x'].value == explicit.params['x'].value


def test_array_residual_is_reduced_by_sum_of_squares():
    result = Minimizer(three_points, make_params(x=10.0)).scalar_minimize()
    # sum of squares is minimized by the mean: (1 + 2 + 6)/3 = 3
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-4)


def test_callable_reduce_fcn_is_used():
    mini = Minimizer(three_points, make_params(x=10.0),
                     reduce_fcn=lambda r: np.abs(r).sum())
    result = mini.scalar_minimize()
    # sum of absolute values is minimized by the median of (1, 2, 6) = 2
    assert result.params['x'].value == pytest.approx(2.0, abs=1e-4)


def test_scalar_objective_is_minimized():
    def objective(params):
        return (params['x'].value - 2.0)**2 + 3.0

    result = Minimizer(objective, make_params(x=8.0)).scalar_minimize()
    # (x-2)^2 + 3 is smallest at x = 2
    assert result.params['x'].value == pytest.approx(2.0, abs=1e-3)


def test_linear_fit_with_fcn_args_and_kws():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 4.0, 4.0, 7.0])
    mini = Minimizer(line_residual, make_params(a=0.0, b=0.0),
                     fcn_args=(x,), fcn_kws={'y': y})
    result = mini.scalar_minimize()
    # xbar = 1.5, ybar = 4, Sxy = 4.5 + 0 + 0 + 4.5 = 9, Sxx = 5
    # a = 9/5 = 1.8, b = 4 - 1.8*1.5 = 1.3
    assert result.params['a'].value == pytest.approx(1.8, abs=1e-4)
    assert result.params['b'].value == pytest.approx(1.3, abs=1e-4)


@pytest.mark.parametrize('start, expected', [(2.0, 1.0), (-2.0, -1.0)])
def test_params_argument_is_starting_point(start, expected):
    seen = []

    def double_well(params):
        seen.append(params['x'].value)
        return (params['x'].value**2 - 1.0)**2

    mini = Minimizer(double_well, make_params(x=0.5))
    result = mini.scalar_minimize(params=make_params(x=start))
    assert seen[0] == pytest.approx(start)
    # minima of (x^2-1)^2 are at +1 and -1; take the one on the starting side
    assert result.params['x'].value == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize('method', ['Nelder-Mead', 'L-BFGS-B', 'Powell'])
def test_parameter_bounds_are_respected(method):
    params = Parameters()
    params.add('x', value=0.0, min=-4.0, max=2.0)

    def objective(p):
        return (p['x'].value - 5.0)**2

    result = Minimizer(objective, params).scalar_minimize(method=method)
    # unconstrained minimum 5 lies above max, so the answer is max = 2
    assert result.params['x'].value == pytest.approx(2.0, abs=1e-3)
    assert result.params['x'].value <= 2.0


def test_parameter_constraint_expression_is_applied():
    params = make_params(x=0.0)
    params.add('y', expr='2*x')

    def residual(p):
        return np.array([p['x'].value - 1.0, p['y'].value - 4.0])

    result = Minimizer(residual, params).scalar_minimize()
    # d/dx[(x-1)^2 + (2x-4)^2] = 10x - 18 = 0, so x = 1.8 and y = 3.6
    assert result.params['x'].value == pytest.approx(1.8, abs=1e-4)
    assert result.params['y'].value == pytest.approx(3.6, abs=1e-4)


def test_fixed_parameter_is_not_varied():
    params = make_params(x=0.0)
    params.add('y', value=5.0, vary=False)
    result = Minimizer(quadratic, params).scalar_minimize()
    assert result.params['y'].value == 5.0
    assert result.params['x'].value == pytest.approx(3.0, abs=1e-3)


def count_calls(params, **minimize_kws):
    rng = np.random.default_rng(0)
    calls = []

    def never_converges(p):
        calls.append(1)
        return rng.uniform(1.0, 2.0)

    mini = Minimizer(never_converges, params)
    try:
        mini.scalar_minimize(**minimize_kws)
    except Exception:
        # the documentation does not say how reaching the limit is reported
        pass
    return len(calls)


@pytest.mark.parametrize('nvars, limit', [
    (1, 4000),  # 2000*(1+1) = 4000
    (2, 6000),  # 2000*(2+1) = 6000
])
def test_default_max_nfev(nvars, limit):
    params = make_params(**{f'p{i}': 1.0 for i in range(nvars)})
    params.add('fixed', value=1.0, vary=False)  # not counted in nvars
    # allow for a few bookkeeping evaluations around the limit
    assert count_calls(params) == pytest.approx(limit, abs=3)


def test_explicit_max_nfev_limits_evaluations():
    calls = count_calls(make_params(x=1.0), max_nfev=50)
    # limit of 50, allowing for a few bookkeeping evaluations
    assert calls == pytest.approx(50, abs=3)


# LOOKS WRONG: "If the objective function returns non-finite values then a ValueError will be raised", I would expect this only for nan_policy='raise', because 'propagate' and 'omit' are documented to handle such values differently.
# LOOKS WRONG: "the sum-of-squares of the array will be used", I would expect "unless reduce_fcn is given", because reduce_fcn is documented to replace the sum of squares for scalar minimizers.
# NOT SETTLED: reaching max_nfev during scalar_minimize; should it return a result flagged as aborted or raise an error?
