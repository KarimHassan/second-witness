import numpy as np
import pytest

from gstools import Exponential
from gstools.krige.base import Krige


def _cond_pos(dim, n=20):
    rng = np.random.default_rng(1234)
    return [rng.uniform(0.0, 3.0, n) for _ in range(dim)]


def _make_krige(dim, **kwargs):
    pos = _cond_pos(dim)
    val = np.sin(pos[0])
    model = Exponential(dim=dim, var=1.0, len_scale=1.0)
    return Krige(model, pos, val, **kwargs)


def _test_points(dim, n=30):
    rng = np.random.default_rng(99)
    return [rng.uniform(-2.0, 2.0, n) for _ in range(dim)]


def _evaluate(func, pts):
    return np.broadcast_to(np.asarray(func(*pts), dtype=float), pts[0].shape)


def _monomials(pts, order):
    dim = len(pts)
    cols = [pts[i] for i in range(dim)]
    if order == 2:
        cols += [pts[i] * pts[j] for i in range(dim) for j in range(i, dim)]
    return cols


def _assert_polynomial_basis(krige, dim, order, count):
    pts = _test_points(dim)
    values = [_evaluate(f, pts) for f in krige.drift_functions]
    # a constant term is not settled by the documentation, so it is set aside
    non_const = [v for v in values if not np.allclose(v, v[0])]
    assert len(non_const) == count
    one = np.ones_like(pts[0])
    got = np.column_stack([one] + non_const)
    want = np.column_stack([one] + _monomials(pts, order))
    # equal spans: rank(got) = rank(want) = rank(both) = 1 + count
    assert np.linalg.matrix_rank(got) == 1 + count
    assert np.linalg.matrix_rank(want) == 1 + count
    assert np.linalg.matrix_rank(np.hstack([got, want])) == 1 + count


@pytest.mark.parametrize(
    "dim, order, count",
    [
        (1, 1, 1),  # x
        (2, 1, 2),  # x, y
        (3, 1, 3),  # x, y, z
        (1, 2, 2),  # x, x^2
        (2, 2, 5),  # 2 linear + 3 quadratic (xx, xy, yy) = 5
        (3, 2, 9),  # 3 linear + 6 quadratic = 9
    ],
)
def test_integer_order_gives_polynomial_drift(dim, order, count):
    krige = _make_krige(dim)
    krige.set_drift_functions(order)
    _assert_polynomial_basis(krige, dim, order, count)


@pytest.mark.parametrize(
    "name, order, count",
    [
        ("linear", 1, 2),  # order 1 in 2D: x, y
        ("quadratic", 2, 5),  # order 2 in 2D: x, y, xx, xy, yy
    ],
)
def test_string_gives_polynomial_drift(name, order, count):
    krige = _make_krige(2)
    krige.set_drift_functions(name)
    _assert_polynomial_basis(krige, 2, order, count)


@pytest.mark.parametrize("name, order", [("linear", 1), ("quadratic", 2)])
def test_string_equals_integer_order(name, order):
    by_name = _make_krige(3)
    by_order = _make_krige(3)
    by_name.set_drift_functions(name)
    by_order.set_drift_functions(order)
    pts = _test_points(3)
    assert len(by_name.drift_functions) == len(by_order.drift_functions)
    for f, g in zip(by_name.drift_functions, by_order.drift_functions):
        np.testing.assert_allclose(_evaluate(f, pts), _evaluate(g, pts))


def test_list_of_callables_is_used():
    def first(x, y):
        return np.sin(x)

    def second(x, y):
        return x * np.exp(y)

    krige = _make_krige(2)
    krige.set_drift_functions([first, second])
    pts = _test_points(2)
    assert len(krige.drift_functions) == 2  # two functions given
    assert krige.drift_no == 2  # 2 internal + 0 external
    assert krige.int_drift_no == 2  # two functions given
    assert krige.ext_drift_no == 0  # no external drift given
    # sin(x) and x*exp(y), in the given order
    np.testing.assert_allclose(
        _evaluate(krige.drift_functions[0], pts), np.sin(pts[0])
    )
    np.testing.assert_allclose(
        _evaluate(krige.drift_functions[1], pts), pts[0] * np.exp(pts[1])
    )


def test_none_removes_drift():
    krige = _make_krige(2, drift_functions="linear")
    krige.set_drift_functions(None)
    assert len(krige.drift_functions) == 0  # no drift requested
    assert krige.drift_no == 0  # 0 internal + 0 external
    assert krige.int_drift_no == 0  # no functions


def test_default_argument_removes_drift():
    krige = _make_krige(2, drift_functions=2)
    krige.set_drift_functions()
    assert len(krige.drift_functions) == 0  # default is None


def test_new_drift_replaces_old_one():
    krige = _make_krige(2, drift_functions="quadratic")

    def only(x, y):
        return x + 2.0 * y

    krige.set_drift_functions([only])
    assert len(krige.drift_functions) == 1  # replaced, not 5 + 1
    assert krige.int_drift_no == 1


@pytest.mark.parametrize(
    "bad",
    [
        [1.0],
        [np.array([1.0, 2.0])],
        [lambda x, y: x, "not callable"],
        [None],
    ],
)
def test_non_callable_raises_value_error(bad):
    krige = _make_krige(2)
    with pytest.raises(ValueError):
        krige.set_drift_functions(bad)


@pytest.mark.parametrize("drift", [1, "linear"])
def test_linear_drift_reproduces_linear_field(drift):
    pos = _cond_pos(2)
    val = 2.0 + 3.0 * pos[0] - 1.5 * pos[1]
    model = Exponential(dim=2, var=1.0, len_scale=1.0)
    krige = Krige(model, pos, val)
    krige.set_drift_functions(drift)
    krige.set_condition()
    target = [np.array([0.5, 4.0, -1.0]), np.array([1.0, 5.0, 2.0])]
    field, _ = krige(target)
    # 2 + 3*0.5 - 1.5*1 = 2.0
    # 2 + 3*4.0 - 1.5*5 = 6.5
    # 2 + 3*(-1) - 1.5*2 = -4.0
    np.testing.assert_allclose(field, [2.0, 6.5, -4.0], atol=1e-6)


def test_quadratic_drift_reproduces_quadratic_field():
    pos = _cond_pos(2)
    x, y = pos
    val = 1.0 + x - 2.0 * y + 0.5 * x**2 + x * y - y**2
    model = Exponential(dim=2, var=1.0, len_scale=1.0)
    krige = Krige(model, pos, val)
    krige.set_drift_functions("quadratic")
    krige.set_condition()
    target = [np.array([1.0, 4.0]), np.array([2.0, -1.0])]
    field, _ = krige(target)
    # (1,2): 1 + 1 - 4 + 0.5 + 2 - 4 = -3.5
    # (4,-1): 1 + 4 + 2 + 8 - 4 - 1 = 10.0
    np.testing.assert_allclose(field, [-3.5, 10.0], atol=1e-5)


# LOOKS WRONG: `cond_mean` is documented as "Trend at the conditions", identical to `cond_trend`; I would expect "Mean at the conditions", since mean and trend are separate constructor arguments.

# NOT SETTLED: polynomial order does not say whether a constant term is among the drift functions; should integer/string drifts include it, particularly when `unbiased=False`?
