import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update


def check(actual, expected):
    """Compare values, ignoring differences such as (1, 1) versus scalar."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert actual.size == expected.size
    np.testing.assert_allclose(
        actual.reshape(expected.shape), expected, rtol=1e-9, atol=1e-12
    )


def two_by_two():
    x = np.array([[1.0], [2.0]])
    P = np.array([[2.0, 0.0], [0.0, 3.0]])
    z = np.array([[7.0], [4.0]])
    R = np.array([[1.0, 0.0], [0.0, 2.0]])
    H = np.array([[1.0, 1.0], [0.0, 1.0]])
    return x, P, z, R, H


def test_univariate_posterior():
    x, P = update(10.0, 4.0, 12.0, 1.0, 1.0)
    # y = 12 - 10 = 2; S = 4 + 1 = 5; K = 4/5
    check(x, 11.6)  # 10 + 0.8 * 2
    check(P, 0.8)  # (1 - 0.8) * 4


def test_univariate_returns_floats():
    x, P = update(10.0, 4.0, 12.0, 1.0, 1.0)
    assert isinstance(x, float)
    assert isinstance(P, float)


def test_documented_univariate_example():
    x, P = update(1, 2, 1, 1, 1)
    check(x, 1.0)  # y = 1 - 1 = 0, so x stays 1
    check(P, 2.0 / 3.0)  # K = 2/(2+1); (1 - 2/3) * 2


def test_univariate_default_H_is_one():
    x, P = update(10.0, 4.0, 12.0, 1.0)
    check(x, 11.6)  # 10 + 4/(4+1) * (12 - 10)
    check(P, 0.8)  # (1 - 4/5) * 4


def test_univariate_return_all():
    result = update(3.0, 4.0, 10.0, 9.0, 2.0, return_all=True)
    assert len(result) == 6
    x, P, y, K, S, log_likelihood = result
    check(y, 4.0)  # 10 - 2*3
    check(S, 25.0)  # 2*4*2 + 9
    check(K, 0.32)  # 4*2/25
    check(x, 4.28)  # 3 + 0.32*4
    check(P, 1.44)  # (1 - 0.32*2) * 4
    # ln N(4; 0, 25) = -0.5 * (ln(2*pi*25) + 4**2/25)
    check(log_likelihood, -0.5 * (np.log(2 * np.pi * 25) + 16 / 25))


def test_default_return_is_only_x_and_P():
    result = update(3.0, 4.0, 10.0, 9.0, 2.0)
    assert len(result) == 2


def test_partial_measurement_of_two_dim_state():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])

    x, P, y, K, S, log_likelihood = update(
        x0, P0, 6.0, R, H, return_all=True
    )

    check(y, [[5.0]])  # 6 - 1
    check(S, [[5.0]])  # 4 + 1
    check(K, [[0.8], [0.4]])  # [4, 2] / 5
    assert np.shape(x) == (2, 1)
    check(x, [[5.0], [4.0]])  # [1 + 0.8*5, 2 + 0.4*5]
    # P - K S K' = [[4-3.2, 2-1.6], [2-1.6, 3-0.8]]
    check(P, [[0.8, 0.4], [0.4, 2.2]])
    # -0.5 * (ln(2*pi*5) + 5**2/5)
    check(log_likelihood, -0.5 * (np.log(2 * np.pi * 5) + 5))


def test_scalar_R_with_one_dim_measurement():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]])
    H = np.array([[1.0, 0.0]])

    x, P = update(x0, P0, 6.0, 1.0, H)

    check(x, [[5.0], [4.0]])  # K = [0.8, 0.4], y = 5
    check(P, [[0.8, 0.4], [0.4, 2.2]])  # P - K*5*K'


def test_two_dim_measurement():
    x0, P0, z, R, H = two_by_two()

    x, P, y, K, S, log_likelihood = update(x0, P0, z, R, H, return_all=True)

    check(y, [[4.0], [2.0]])  # [7, 4] - [1+2, 2]
    check(S, [[6.0, 3.0], [3.0, 5.0]])  # HPH' = [[5,3],[3,3]], plus R
    # PH' = [[2,0],[3,3]]; inv(S) = [[5,-3],[-3,6]]/21
    check(K, np.array([[10.0, -6.0], [6.0, 9.0]]) / 21)
    assert np.shape(x) == (2, 1)
    check(x, [[7.0 / 3.0], [4.0]])  # [1 + 28/21, 2 + 42/21]
    # (I - KH)P = [[11,-4],[-6,6]]/21 @ diag(2,3)
    check(P, np.array([[22.0, -12.0], [-12.0, 18.0]]) / 21)
    # det(S) = 21; y' inv(S) y = 56/21 = 8/3
    check(
        log_likelihood,
        -0.5 * (2 * np.log(2 * np.pi) + np.log(21) + 8 / 3),
    )


@pytest.mark.parametrize(
    "z",
    [[7.0, 4.0], np.array([7.0, 4.0]), np.array([[7.0], [4.0]])],
    ids=["list", "flat_array", "column"],
)
def test_z_convertible_to_column_vector(z):
    x0, P0, _, R, H = two_by_two()

    x, P = update(x0, P0, z, R, H)

    assert np.shape(x) == (2, 1)
    check(x, [[7.0 / 3.0], [4.0]])  # [1 + 28/21, 2 + 42/21]
    check(P, np.array([[22.0, -12.0], [-12.0, 18.0]]) / 21)  # (I - KH)P


def test_default_H_with_matching_dimensions():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[2.0, 0.0], [0.0, 4.0]])
    R = np.array([[2.0, 0.0], [0.0, 4.0]])
    z = np.array([[3.0], [6.0]])

    x, P = update(x0, P0, z, R)

    check(x, [[2.0], [4.0]])  # K = 0.5*I; x0 + 0.5*[2, 4]
    check(P, [[1.0, 0.0], [0.0, 2.0]])  # 0.5 * P0


def test_none_measurement_leaves_scalars_unchanged():
    x, P = update(10.0, 4.0, None, 1.0, 1.0)
    check(x, 10.0)  # unchanged
    check(P, 4.0)  # unchanged


def test_none_measurement_leaves_arrays_unchanged():
    x0, P0, _, R, H = two_by_two()

    x, P = update(x0, P0, None, R, H)

    check(x, [[1.0], [2.0]])  # unchanged
    check(P, [[2.0, 0.0], [0.0, 3.0]])  # unchanged


# LOOKS WRONG: H is documented as numpy.array(dim_x, dim_x), I would expect (dim_z, dim_x), because H maps the state into measurement space and R and z are sized by dim_z.
# LOOKS WRONG: Returns lists x and P as numpy.array, but the description says all-float inputs return floats for x and P, so the type should read "numpy.array or float".
# LOOKS WRONG: The example "update(x, P, 1" is cut off, I would expect a complete multivariate call with R (and optionally H) and a closing parenthesis.
# NOT SETTLED: A float R with dim_z > 1 could mean R times the identity or R added to every element of S; which is intended?
