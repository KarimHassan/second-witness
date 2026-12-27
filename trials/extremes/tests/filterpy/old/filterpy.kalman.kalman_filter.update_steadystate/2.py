import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update_steadystate


def test_docstring_univariate_example():
    # H = 1: x + K*(z - H*x) = 1 + 1*(2 - 1) = 2
    assert update_steadystate(1, 2, 1) == pytest.approx(2)


def test_scalar_floats_return_float():
    # 10 + 0.25*(14 - 10) = 11
    result = update_steadystate(10.0, 14.0, 0.25)
    assert isinstance(result, float)
    assert result == pytest.approx(11.0)


def test_scalar_with_measurement_function():
    # residual = 11 - 2*3 = 5; 3 + 0.4*5 = 5
    result = update_steadystate(3.0, 11.0, 0.4, H=2.0)
    assert result == pytest.approx(5.0)


def test_scalar_negative_residual():
    # 5 + 0.5*(1 - 5) = 3
    assert update_steadystate(5.0, 1.0, 0.5) == pytest.approx(3.0)


def test_scalar_zero_gain_keeps_state():
    # 7 + 0*(100 - 7) = 7
    assert update_steadystate(7.0, 100.0, 0.0) == pytest.approx(7.0)


def test_scalar_unit_gain_takes_measurement():
    # 7 + 1*(100 - 7) = 100
    assert update_steadystate(7.0, 100.0, 1.0) == pytest.approx(100.0)


def test_none_measurement_scalar_unchanged():
    assert update_steadystate(4.5, None, 0.3) == pytest.approx(4.5)


def test_none_measurement_vector_unchanged():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    result = update_steadystate(x, None, K, H)
    np.testing.assert_allclose(result, [[1.0], [2.0]])


def test_vector_state_scalar_measurement():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    result = update_steadystate(x, 5.0, K, H)
    # residual = 5 - 1 = 4; x = [1 + 0.5*4, 2 + 0.25*4] = [3, 3]
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[3.0], [3.0]])


def test_vector_measurement_non_square_H():
    x = np.array([[1.0], [2.0], [3.0]])
    H = np.array([[1.0, 1.0, 0.0],
                  [0.0, 0.0, 2.0]])
    K = np.array([[0.5, 0.0],
                  [0.0, 0.5],
                  [0.25, 0.25]])
    z = np.array([[7.0], [10.0]])
    result = update_steadystate(x, z, K, H)
    # Hx = [1+2, 2*3] = [3, 6]; residual = [4, 4]
    # K*residual = [2, 2, 0.25*4 + 0.25*4 = 2]; x = [3, 4, 5]
    assert result.shape == (3, 1)
    np.testing.assert_allclose(result, [[3.0], [4.0], [5.0]])


@pytest.mark.parametrize("z", [
    [5.0, 8.0],
    np.array([5.0, 8.0]),
    [[5.0], [8.0]],
])
def test_array_like_measurement_converted_to_column(z):
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5, 0.0],
                  [0.0, 0.5]])
    H = np.eye(2)
    result = update_steadystate(x, z, K, H)
    # residual = [5-1, 8-2] = [4, 6]; x = [1+2, 2+3] = [3, 5]
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[3.0], [5.0]])


def test_default_H_with_matching_dimensions():
    x = np.array([[2.0], [4.0]])
    K = np.array([[0.5, 0.25],
                  [0.0, 0.5]])
    z = np.array([[6.0], [12.0]])
    result = update_steadystate(x, z, K)
    # residual = [6-2, 12-4] = [4, 8]
    # K*residual = [0.5*4 + 0.25*8 = 4, 0.5*8 = 4]; x = [6, 8]
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[6.0], [8.0]])


# LOOKS WRONG: H is documented as (dim_x, dim_x), I would expect (dim_z, dim_x), because H maps the state into measurement space.
# LOOKS WRONG: the example "update_steadystate(x, P, z, H)" passes P and omits K, I would expect "update_steadystate(x, z, K, H)", matching the signature.
# LOOKS WRONG: the text says floats are returned "for x, P", I would expect only x, because the function takes no P and documents only x as its return.
# NOT SETTLED: H omitted when dim_x differs from dim_z (e.g. dim_x=2, dim_z=1): should the scalar 1 be broadcast across the state, or is H required?
