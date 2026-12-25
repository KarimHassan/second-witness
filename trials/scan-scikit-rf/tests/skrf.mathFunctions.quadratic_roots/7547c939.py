import numpy as np
import pytest

from skrf.mathFunctions import quadratic_roots


def assert_roots(result, r1, r2, rtol=1e-12, atol=0.0):
    """Check an unordered pair of roots elementwise, each to its own relative precision."""
    x1, x2 = result
    x1, x2, r1, r2 = np.broadcast_arrays(x1, x2, r1, r2)

    def close(x, r):
        return np.abs(x - r) <= atol + rtol * np.abs(r)

    direct = close(x1, r1) & close(x2, r2)
    swapped = close(x1, r2) & close(x2, r1)
    assert np.all(direct | swapped), f"got {x1}, {x2}; expected {r1}, {r2}"


def test_returns_tuple_of_two_complex_arrays():
    result = quadratic_roots(1, -3, 2)
    assert isinstance(result, tuple)
    assert len(result) == 2
    for x in result:
        assert isinstance(x, np.ndarray)
        assert np.iscomplexobj(x)


@pytest.mark.parametrize(
    "a, b, c, r1, r2",
    [
        # (x - 1)(x - 2) = x^2 - 3x + 2
        (1, -3, 2, 1, 2),
        # (x + 1)(x + 2) = x^2 + 3x + 2
        (1, 3, 2, -1, -2),
        # 2(x - 3)(x + 5) = 2x^2 + 4x - 30
        (2, 4, -30, 3, -5),
        # -(x - 4)(x - 0.5) = -x^2 + 4.5x - 2
        (-1, 4.5, -2, 4, 0.5),
        # (x - 3)^2 = x^2 - 6x + 9
        (1, -6, 9, 3, 3),
        # x^2 + 1 = 0 -> x = +-j
        (1, 0, 1, 1j, -1j),
        # x^2 - 4 = 0 -> x = +-2
        (1, 0, -4, 2, -2),
        # x^2 + 2x + 5: (-2 +- sqrt(4 - 20)) / 2 = -1 +- 2j
        (1, 2, 5, -1 + 2j, -1 - 2j),
        # x (x + 5): roots 0 and -5
        (1, 5, 0, 0, -5),
        # x (2x - 8): roots 0 and 8 / 2 = 4
        (2, -8, 0, 0, 4),
    ],
)
def test_known_roots(a, b, c, r1, r2):
    assert_roots(quadratic_roots(a, b, c), r1, r2, atol=1e-12)


def test_double_root_at_zero():
    # 3x^2 = 0 -> both roots are 0
    assert_roots(quadratic_roots(3, 0, 0), 0, 0, atol=1e-15)


@pytest.mark.parametrize(
    "a, b, c, r1, r2",
    [
        # complex roots 1+2j, 3-j: sum = 4+j, product = 3 - j + 6j + 2 = 5+5j
        (1, -(4 + 1j), 5 + 5j, 1 + 2j, 3 - 1j),
        # j (x - 1)(x - j) = j x^2 + j(-1 - j) x + j*j = j x^2 + (1 - j) x - 1
        (1j, 1 - 1j, -1, 1, 1j),
        # (x - (1+j))^2 = x^2 - (2+2j) x + 2j
        (1, -(2 + 2j), 2j, 1 + 1j, 1 + 1j),
        # x^2 - j = 0 -> x = +-(1+j)/sqrt(2)
        (1, 0, -1j, (1 + 1j) / np.sqrt(2), -(1 + 1j) / np.sqrt(2)),
    ],
)
def test_complex_coefficients(a, b, c, r1, r2):
    assert_roots(quadratic_roots(a, b, c), r1, r2, atol=1e-12)


@pytest.mark.parametrize(
    "a, b, c, r1, r2",
    [
        # x^2 + 1e8 x + 1: large = -1e8 (to 1e-16), small = c/a / large = -1e-8
        (1, 1e8, 1, -1e8, -1e-8),
        # x^2 - 1e8 x + 1: large = 1e8, small = 1 / 1e8 = 1e-8
        (1, -1e8, 1, 1e8, 1e-8),
        # x^2 + 1e8 x - 1: large = -1e8, small = -1 / -1e8 = 1e-8
        (1, 1e8, -1, -1e8, 1e-8),
        # x^2 - 1e8 x - 1: large = 1e8, small = -1 / 1e8 = -1e-8
        (1, -1e8, -1, 1e8, -1e-8),
        # 1e-12 x^2 + x + 1: large = -b/a = -1e12, plus 1; small = (c/a) / large
        # small = -1 - 1e-12, large = 1e12 / small = -1e12 + 1
        (1e-12, 1, 1, -1e12 + 1, -1 - 1e-12),
        # x^2 + 1e8j x + 1: large = -1e8j, small = 1 / (-1e8j) = 1e-8j
        (1, 1e8j, 1, -1e8j, 1e-8j),
        # x^2 - 1e8j x + 1: large = 1e8j, small = 1 / 1e8j = -1e-8j
        (1, -1e8j, 1, 1e8j, -1e-8j),
        # roots 1e8(1+j) and 1e-8: b = -(sum), c = product = 1+j
        (1, -(1e8 + 1e-8 + 1e8j), 1 + 1j, 1e8 + 1e8j, 1e-8),
    ],
)
def test_no_subtractive_cancellation(a, b, c, r1, r2):
    assert_roots(quadratic_roots(a, b, c), r1, r2)


@pytest.mark.parametrize(
    "b, c, root",
    [
        # 2x - 6 = 0 -> x = 3
        (2, -6, 3),
        # -4x - 2 = 0 -> x = -0.5
        (-4, -2, -0.5),
        # j x + 1 = 0 -> x = -1/j = j
        (1j, 1, 1j),
        # 5x = 0 -> x = 0
        (5, 0, 0),
    ],
)
def test_linear_equation_when_a_is_zero(b, c, root):
    assert_roots(quadratic_roots(0, b, c), root, root, atol=1e-15)


def test_array_inputs():
    # x^2 - 3x + 2 -> 1, 2 ; x^2 + 1 -> +-j ; 2x^2 + 4x - 30 -> 3, -5
    a = np.array([1, 1, 2])
    b = np.array([-3, 0, 4])
    c = np.array([2, 1, -30])
    result = quadratic_roots(a, b, c)
    assert result[0].shape == (3,)
    assert result[1].shape == (3,)
    assert_roots(result, np.array([1, 1j, 3]), np.array([2, -1j, -5]), atol=1e-12)


def test_list_inputs():
    # x^2 - 5x + 6 -> 2, 3 ; x^2 + 3x + 2 -> -1, -2
    result = quadratic_roots([1, 1], [-5, 3], [6, 2])
    assert_roots(result, np.array([2, -1]), np.array([3, -2]))


def test_array_mixing_linear_and_quadratic_elements():
    # 0x^2 + 2x - 6 -> 3, 3 ; x^2 - 3x + 2 -> 1, 2 ; x^2 + 1e8 x + 1 -> -1e8, -1e-8
    a = np.array([0, 1, 1])
    b = np.array([2, -3, 1e8])
    c = np.array([-6, 2, 1])
    result = quadratic_roots(a, b, c)
    assert_roots(result, np.array([3, 1, -1e8]), np.array([3, 2, -1e-8]))


def test_two_dimensional_inputs_keep_shape():
    # roots chosen first; a = 1, b = -(r1 + r2), c = r1 * r2
    r1 = np.array([[1, 2], [3j, -4]])
    r2 = np.array([[5, -6], [7, 8j]])
    result = quadratic_roots(np.ones((2, 2)), -(r1 + r2), r1 * r2)
    assert result[0].shape == (2, 2)
    assert result[1].shape == (2, 2)
    assert_roots(result, r1, r2)
