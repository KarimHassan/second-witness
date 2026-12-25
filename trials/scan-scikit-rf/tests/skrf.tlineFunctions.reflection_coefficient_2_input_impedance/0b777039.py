import numpy as np
import pytest

from skrf.tlineFunctions import reflection_coefficient_2_input_impedance


@pytest.mark.parametrize(
    "z0, gamma, expected",
    [
        # 50 * (1 + 0) / (1 - 0) = 50 * 1 = 50
        (50, 0, 50),
        # 50 * 1.5 / 0.5 = 50 * 3 = 150
        (50, 0.5, 150),
        # 75 * 0.5 / 1.5 = 75 / 3 = 25
        (75, -0.5, 25),
        # 50 * (4/3) / (2/3) = 50 * 2 = 100
        (50, 1 / 3, 100),
        # 50 * 0 / 2 = 0
        (50, -1, 0),
        # 50 * 3 / (-1) = -150
        (50, 2, -150),
    ],
)
def test_real_values(z0, gamma, expected):
    result = reflection_coefficient_2_input_impedance(z0, gamma)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize(
    "z0, gamma, expected",
    [
        # (1+0.5j)/(1-0.5j) = (0.75+1j)/1.25 = 0.6+0.8j; * 50 = 30+40j
        (50, 0.5j, 30 + 40j),
        # (1+0.5(-j))/(1+0.5j) = 0.6-0.8j; * 50 = 30-40j
        (50, -0.5j, 30 - 40j),
        # (1+j)/(1-j) = j; * 50 = 50j
        (50, 1j, 50j),
        # (1.2+0.4j)/(0.8-0.4j) = (0.8+0.8j)/0.8 = 1+1j; * 50 = 50+50j
        (50, 0.2 + 0.4j, 50 + 50j),
        # (50-10j) * 1.5/0.5 = (50-10j) * 3 = 150-30j
        (50 - 10j, 0.5, 150 - 30j),
        # (50-10j) * (0.6+0.8j) = 30+40j-6j+8 = 38+34j
        (50 - 10j, 0.5j, 38 + 34j),
    ],
)
def test_complex_values(z0, gamma, expected):
    result = reflection_coefficient_2_input_impedance(z0, gamma)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_keyword_arguments():
    # 75 * 1.5 / 0.5 = 225
    result = reflection_coefficient_2_input_impedance(Gamma=0.5, z0=75)
    np.testing.assert_allclose(result, 225)


def test_array_gamma():
    gamma = np.array([0, 0.5, -0.5, 0.5j])
    # 50*1, 50*3, 50/3, 50*(0.6+0.8j)
    expected = np.array([50, 150, 50 / 3, 30 + 40j])
    result = reflection_coefficient_2_input_impedance(50, gamma)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected)


def test_array_z0():
    z0 = np.array([50, 75, 100])
    # z0 * 1.5/0.5 = z0 * 3
    expected = np.array([150, 225, 300])
    result = reflection_coefficient_2_input_impedance(z0, 0.5)
    np.testing.assert_allclose(result, expected)


def test_elementwise_arrays():
    z0 = np.array([50, 75])
    gamma = np.array([0.5, -0.5])
    # 50 * 3 = 150; 75 / 3 = 25
    expected = np.array([150, 25])
    result = reflection_coefficient_2_input_impedance(z0, gamma)
    np.testing.assert_allclose(result, expected)


def test_list_gamma():
    # 50 * 1 = 50; 50 * 3 = 150
    result = reflection_coefficient_2_input_impedance(50, [0, 0.5])
    np.testing.assert_allclose(result, [50, 150])


def test_inputs_not_modified():
    z0 = np.array([50.0, 75.0])
    gamma = np.array([0.5, -0.5])
    reflection_coefficient_2_input_impedance(z0, gamma)
    np.testing.assert_array_equal(z0, [50.0, 75.0])
    np.testing.assert_array_equal(gamma, [0.5, -0.5])
