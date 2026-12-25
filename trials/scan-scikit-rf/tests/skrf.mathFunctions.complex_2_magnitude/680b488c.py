import numpy as np
import pytest

from skrf.mathFunctions import complex_2_magnitude


@pytest.mark.parametrize(
    "z, expected",
    [
        (3 + 4j, 5.0),  # sqrt(3^2 + 4^2) = sqrt(25) = 5
        (-3 + 4j, 5.0),  # sqrt((-3)^2 + 4^2) = 5
        (-3 - 4j, 5.0),  # sqrt((-3)^2 + (-4)^2) = 5
        (3 - 4j, 5.0),  # sqrt(3^2 + (-4)^2) = 5
        (5 + 12j, 13.0),  # sqrt(25 + 144) = sqrt(169) = 13
        (1 + 1j, 1.4142135623730951),  # sqrt(1 + 1) = sqrt(2)
        (2j, 2.0),  # sqrt(0 + 4) = 2
        (-7 + 0j, 7.0),  # sqrt(49 + 0) = 7
        (-2.5, 2.5),  # real input: sqrt((-2.5)^2) = 2.5
        (0j, 0.0),  # sqrt(0 + 0) = 0
    ],
)
def test_scalar_magnitude(z, expected):
    result = complex_2_magnitude(z)
    assert np.ndim(result) == 0
    assert np.isrealobj(result)
    assert result == pytest.approx(expected)


def test_array_magnitude():
    z = np.array([3 + 4j, -5 - 12j, 8 - 15j, -1j])
    # sqrt(9+16)=5, sqrt(25+144)=13, sqrt(64+225)=17, sqrt(0+1)=1
    expected = np.array([5.0, 13.0, 17.0, 1.0])
    result = complex_2_magnitude(z)
    assert isinstance(result, np.ndarray)
    assert result.shape == expected.shape
    assert np.isrealobj(result)
    np.testing.assert_allclose(result, expected)


def test_list_input():
    result = complex_2_magnitude([6 + 8j, 7 - 24j])
    # sqrt(36+64)=10, sqrt(49+576)=25
    np.testing.assert_allclose(result, [10.0, 25.0])


def test_multidimensional_shape_preserved():
    z = np.array([[3 + 4j, 1j], [-2 + 0j, 9 - 40j]])
    # sqrt(9+16)=5, sqrt(1)=1, sqrt(4)=2, sqrt(81+1600)=41
    expected = np.array([[5.0, 1.0], [2.0, 41.0]])
    result = complex_2_magnitude(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_large_components():
    # sqrt((3e200)^2 + (4e200)^2) = 5e200; the true result is representable
    result = complex_2_magnitude(3e200 + 4e200j)
    assert result == pytest.approx(5e200)


def test_small_components():
    # sqrt((3e-200)^2 + (4e-200)^2) = 5e-200
    result = complex_2_magnitude(3e-200 + 4e-200j)
    assert result == pytest.approx(5e-200, abs=0)


def test_input_not_modified():
    z = np.array([3 + 4j, 5 - 12j])
    original = z.copy()
    complex_2_magnitude(z)
    np.testing.assert_array_equal(z, original)
