import numpy as np
import pytest

from skrf.tlineFunctions import load_impedance_2_reflection_coefficient


@pytest.mark.parametrize(
    "z0, zl, expected",
    [
        (50, 100, 1 / 3),            # (100-50)/(100+50) = 50/150 = 1/3
        (50, 25, -1 / 3),            # (25-50)/(25+50) = -25/75 = -1/3
        (75, 25, -0.5),              # (25-75)/(25+75) = -50/100 = -0.5
        (50, 50, 0),                 # (50-50)/(50+50) = 0/100 = 0
        (50, 0, -1),                 # (0-50)/(0+50) = -1
        (50, 50j, 1j),               # (-50+50j)/(50+50j) = (-1+j)(1-j)/2 = j
        (50, -50j, -1j),             # (-50-50j)/(50-50j) = (-1-j)(1+j)/2 = -j
        (50, 30 + 40j, 0.5j),        # (-20+40j)/(80+40j) = (-1+2j)(4-2j)/20 = 10j/20
        (50 + 50j, 50 - 50j, -1j),   # (-100j)/(100) = -j
    ],
)
def test_scalar_values(z0, zl, expected):
    gamma = load_impedance_2_reflection_coefficient(z0, zl)
    np.testing.assert_allclose(gamma, [expected], rtol=1e-12, atol=1e-12)


def test_scalar_inputs_give_1d_complex_array():
    gamma = load_impedance_2_reflection_coefficient(50, 100)
    assert isinstance(gamma, np.ndarray)
    assert gamma.shape == (1,)
    assert np.iscomplexobj(gamma)


def test_array_load_impedance():
    gamma = load_impedance_2_reflection_coefficient(50, np.array([0, 50, 150]))
    # (0-50)/50 = -1; (50-50)/100 = 0; (150-50)/200 = 0.5
    np.testing.assert_allclose(gamma, [-1, 0, 0.5], atol=1e-12)
    assert gamma.shape == (3,)
    assert np.iscomplexobj(gamma)


def test_array_characteristic_impedance():
    gamma = load_impedance_2_reflection_coefficient(np.array([50, 75]), 150)
    # (150-50)/200 = 0.5; (150-75)/225 = 1/3
    np.testing.assert_allclose(gamma, [0.5, 1 / 3], rtol=1e-12)
    assert gamma.shape == (2,)


def test_both_arrays_elementwise():
    gamma = load_impedance_2_reflection_coefficient(
        np.array([50, 100]), np.array([150, 25])
    )
    # (150-50)/200 = 0.5; (25-100)/125 = -0.6
    np.testing.assert_allclose(gamma, [0.5, -0.6], rtol=1e-12)
    assert gamma.shape == (2,)


def test_list_inputs():
    gamma = load_impedance_2_reflection_coefficient([50, 50], [100, 25])
    # (100-50)/150 = 1/3; (25-50)/75 = -1/3
    np.testing.assert_allclose(gamma, [1 / 3, -1 / 3], rtol=1e-12)
    assert gamma.shape == (2,)


# LOOKS WRONG: `zl` is called "load impedance (aka input impedance)", I would expect just "load impedance", because a line's input impedance generally differs from its load impedance away from the load plane.
