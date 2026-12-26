import numpy as np
import pytest

from gstools.tools.misc import eval_func


def test_callable_unstructured_1d():
    def func(x):
        return 2.0 * x + 1.0

    result = eval_func(func, [np.array([0.0, 1.0, 2.5])], 1)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    # 2*0+1=1, 2*1+1=3, 2*2.5+1=6
    np.testing.assert_allclose(result, [1.0, 3.0, 6.0])


def test_callable_unstructured_2d_argument_order():
    def func(x, y):
        return 10.0 * x + y

    pos = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
    result = eval_func(func, pos, 2, mesh_type="unstructured")
    assert result.shape == (3,)
    # 10*1+4=14, 10*2+5=25, 10*3+6=36
    np.testing.assert_allclose(result, [14.0, 25.0, 36.0])


def test_callable_unstructured_3d_argument_order():
    def func(x, y, z):
        return 100.0 * x + 10.0 * y + z

    pos = [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])]
    result = eval_func(func, pos, 3)
    assert result.shape == (2,)
    # 100*1+10*3+5=135, 100*2+10*4+6=246
    np.testing.assert_allclose(result, [135.0, 246.0])


def test_callable_accepts_plain_lists_as_positions():
    def func(x, y):
        return x - y

    result = eval_func(func, [[5.0, 7.0], [1.0, 10.0]], 2)
    # 5-1=4, 7-10=-3
    np.testing.assert_allclose(result, [4.0, -3.0])


def test_callable_structured_1d():
    def func(x):
        return x**2

    result = eval_func(func, [[1.0, 2.0, 3.0]], 1, mesh_type="structured")
    assert result.shape == (3,)
    # 1^2=1, 2^2=4, 3^2=9
    np.testing.assert_allclose(result, [1.0, 4.0, 9.0])


def test_callable_structured_2d_covers_all_grid_points():
    def func(x, y):
        return 100.0 * x + y

    pos = [[1.0, 2.0], [10.0, 20.0, 30.0]]
    result = eval_func(func, pos, 2, mesh_type="structured")
    assert result.size == 6  # 2*3=6
    # x=1: 110, 120, 130; x=2: 210, 220, 230
    np.testing.assert_allclose(
        np.sort(result.ravel()),
        [110.0, 120.0, 130.0, 210.0, 220.0, 230.0],
    )


def test_callable_structured_3d_covers_all_grid_points():
    def func(x, y, z):
        return 100.0 * x + 10.0 * y + z

    pos = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    result = eval_func(func, pos, 3, mesh_type="structured")
    assert result.size == 8  # 2*2*2=8
    # x=1: 135, 136, 145, 146; x=2: 235, 236, 245, 246
    np.testing.assert_allclose(
        np.sort(result.ravel()),
        [135.0, 136.0, 145.0, 146.0, 235.0, 236.0, 245.0, 246.0],
    )


@pytest.mark.parametrize("func_val, expected", [(3.5, 3.5), (None, 0.0)])
def test_single_value_fills_unstructured_field(func_val, expected):
    pos = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    result = eval_func(func_val, pos, 2)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)
    # every one of the 3 points holds the value (None -> 0)
    np.testing.assert_allclose(result, [expected, expected, expected])


@pytest.mark.parametrize("func_val, expected", [(-2.25, -2.25), (None, 0.0)])
def test_single_value_fills_structured_field(func_val, expected):
    pos = [[0.0, 1.0], [2.0, 3.0, 4.0]]
    result = eval_func(func_val, pos, 2, mesh_type="structured")
    assert result.size == 6  # 2*3=6
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("func_val, expected", [(1.5, 1.5), (None, 0.0)])
def test_single_value_fills_vector_field(func_val, expected):
    pos = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    result = eval_func(func_val, pos, 2, value_type="vector")
    assert result.size == 6  # 2 components * 3 points = 6
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("mesh_type", ["structured", "unstructured"])
def test_broadcast_returns_single_value(mesh_type):
    pos = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    result = eval_func(4.0, pos, 2, mesh_type=mesh_type, broadcast=True)
    assert np.asarray(result).size == 1  # one value, not a filled field
    assert np.asarray(result).item() == pytest.approx(4.0)


def test_broadcast_does_not_collapse_callable_result():
    def func(x):
        return 3.0 * x

    result = eval_func(func, [[1.0, 2.0, 3.0]], 1, broadcast=True)
    # no single value was given: 3*1=3, 3*2=6, 3*3=9
    np.testing.assert_allclose(result, [3.0, 6.0, 9.0])


# LOOKS WRONG: the return type is stated as numpy.ndarray, but broadcast=True promises "a single value"; I would expect the docs to say whether that is a scalar or an array, because the two statements may not agree.
# NOT SETTLED: structured output layout; is the result shaped (nx, ny, ...) with x on the first axis, or ordered or flattened some other way?
# NOT SETTLED: vector fields; is the result laid out as (dim, points) or (points, dim), and what must a vector-valued callable return?
