import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update_steadystate


def test_docstring_univariate_example():
    # H = 1: 1 + 1 * (2 - 1 * 1) = 2
    assert update_steadystate(1, 2, 1) == pytest.approx(2)


def test_scalar_default_H():
    # 10 + 0.5 * (12 - 1 * 10) = 11
    assert update_steadystate(10.0, 12.0, 0.5) == pytest.approx(11.0)


def test_scalar_explicit_H():
    # 3 + 0.25 * (10 - 2 * 3) = 3 + 0.25 * 4 = 4
    assert update_steadystate(3.0, 10.0, 0.25, H=2.0) == pytest.approx(4.0)


def test_all_floats_return_float():
    # 1 + 0.5 * (4 - 2 * 1) = 2
    result = update_steadystate(1.0, 4.0, 0.5, 2.0)
    assert isinstance(result, float)
    assert result == pytest.approx(2.0)


def test_zero_residual_leaves_state_unchanged():
    # 4 + 0.7 * (12 - 3 * 4) = 4
    assert update_steadystate(4.0, 12.0, 0.7, 3.0) == pytest.approx(4.0)


def test_scalar_z_none_leaves_state_unchanged():
    assert update_steadystate(5.0, None, 0.5, 2.0) == pytest.approx(5.0)


def test_vector_z_none_leaves_state_unchanged():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    result = update_steadystate(x, None, K, H)
    np.testing.assert_allclose(result, [[1.0], [2.0]])


@pytest.mark.parametrize("z", [3.0, [3.0], np.array([[3.0]])])
def test_one_dimensional_measurement_forms(z):
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    result = update_steadystate(x, z, K, H)
    # residual = 3 - (1*1 + 0*2) = 2
    # x = [1 + 0.5*2, 2 + 0.25*2] = [2, 2.5]
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[2.0], [2.5]])


@pytest.mark.parametrize(
    "z", [[10.0, 8.0], np.array([10.0, 8.0]), np.array([[10.0], [8.0]])]
)
def test_multidimensional_measurement(z):
    x = np.array([[1.0], [2.0], [3.0]])
    H = np.array([[1.0, 0.0, 1.0],
                  [0.0, 2.0, 0.0]])
    K = np.array([[0.5, 0.0],
                  [0.0, 0.25],
                  [0.1, 0.2]])
    result = update_steadystate(x, z, K, H)
    # Hx = [1 + 3, 2*2] = [4, 4]; residual = [10 - 4, 8 - 4] = [6, 4]
    # K*residual = [0.5*6, 0.25*4, 0.1*6 + 0.2*4] = [3, 1, 1.4]
    # x = [1 + 3, 2 + 1, 3 + 1.4] = [4, 3, 4.4]
    assert result.shape == (3, 1)
    np.testing.assert_allclose(result, [[4.0], [3.0], [4.4]])


def test_multidimensional_default_H():
    x = np.array([[1.0], [2.0]])
    z = np.array([[3.0], [6.0]])
    K = np.array([[0.5, 0.1],
                  [0.2, 0.25]])
    result = update_steadystate(x, z, K)
    # residual = z - x = [2, 4]
    # K*residual = [0.5*2 + 0.1*4, 0.2*2 + 0.25*4] = [1.4, 1.4]
    # x = [1 + 1.4, 2 + 1.4] = [2.4, 3.4]
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[2.4], [3.4]])


# LOOKS WRONG: the example is `update_steadystate(x, P, z, H)`, but I would expect `update_steadystate(x, z, K, H)`, because the signature has no P and requires K in third position.
# LOOKS WRONG: H is documented as numpy.array(dim_x, dim_x), but I would expect (dim_z, dim_x), because H maps the state into measurement space so that z - Hx is defined.
# LOOKS WRONG: the text says floats are returned "for x, P", but I would expect only x, because the Returns section lists only x and a steady-state update takes no P.
