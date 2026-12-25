import numpy as np
import pytest

from skrf.tlineFunctions import Gamma0_2_swr


@pytest.mark.parametrize(
    "gamma, expected",
    [
        (0.5, 3.0),  # (1 + 0.5) / (1 - 0.5) = 1.5 / 0.5 = 3
        (0.2, 1.5),  # (1 + 0.2) / (1 - 0.2) = 1.2 / 0.8 = 1.5
        (1 / 3, 2.0),  # (4/3) / (2/3) = 2
        (0.9, 19.0),  # (1 + 0.9) / (1 - 0.9) = 1.9 / 0.1 = 19
        (0.0, 1.0),  # (1 + 0) / (1 - 0) = 1
    ],
)
def test_real_positive_reflection_coefficient(gamma, expected):
    assert Gamma0_2_swr(gamma) == pytest.approx(expected)


@pytest.mark.parametrize(
    "gamma, expected",
    [
        (-0.5, 3.0),  # |-0.5| = 0.5; 1.5 / 0.5 = 3
        (-0.2, 1.5),  # |-0.2| = 0.2; 1.2 / 0.8 = 1.5
    ],
)
def test_negative_real_uses_magnitude(gamma, expected):
    assert Gamma0_2_swr(gamma) == pytest.approx(expected)


@pytest.mark.parametrize(
    "gamma, expected",
    [
        (0.5j, 3.0),  # |0.5j| = 0.5; 1.5 / 0.5 = 3
        (-0.5j, 3.0),  # |-0.5j| = 0.5; 1.5 / 0.5 = 3
        (0.3 + 0.4j, 3.0),  # sqrt(0.09 + 0.16) = 0.5; 1.5 / 0.5 = 3
        (-0.48 - 0.64j, 9.0),  # sqrt(0.2304 + 0.4096) = 0.8; 1.8 / 0.2 = 9
    ],
)
def test_complex_uses_magnitude(gamma, expected):
    result = Gamma0_2_swr(gamma)
    assert np.imag(result) == pytest.approx(0.0)
    assert np.real(result) == pytest.approx(expected)


def test_array_input_is_elementwise():
    gamma = np.array([0.0, 0.2, -0.5, 0.3 + 0.4j, 0.8j])
    # 1/1 = 1; 1.2/0.8 = 1.5; 1.5/0.5 = 3; 1.5/0.5 = 3; 1.8/0.2 = 9
    expected = np.array([1.0, 1.5, 3.0, 3.0, 9.0])
    result = Gamma0_2_swr(gamma)
    assert np.shape(result) == gamma.shape
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_array_keeps_shape():
    gamma = np.array([[0.2, 0.5], [0.8, 0.9]])
    # 1.2/0.8 = 1.5; 1.5/0.5 = 3; 1.8/0.2 = 9; 1.9/0.1 = 19
    expected = np.array([[1.5, 3.0], [9.0, 19.0]])
    result = Gamma0_2_swr(gamma)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_list_input():
    # 1.5/0.5 = 3; 1.8/0.2 = 9
    np.testing.assert_allclose(Gamma0_2_swr([0.5, 0.8]), [3.0, 9.0])
