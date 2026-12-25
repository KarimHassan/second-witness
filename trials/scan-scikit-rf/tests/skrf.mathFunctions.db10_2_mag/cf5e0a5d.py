import numpy as np
import pytest

from skrf.mathFunctions import db10_2_mag


@pytest.mark.parametrize(
    "z, expected",
    [
        (0, 1.0),  # 10**(0/10) = 10**0 = 1
        (10, 10.0),  # 10**(10/10) = 10**1 = 10
        (20, 100.0),  # 10**(20/10) = 10**2 = 100
        (30.0, 1000.0),  # 10**(30/10) = 10**3 = 1000
        (-10, 0.1),  # 10**(-10/10) = 10**-1 = 0.1
        (-30, 0.001),  # 10**(-30/10) = 10**-3 = 0.001
        (5, 3.1622776601683795),  # 10**(5/10) = sqrt(10)
        (3, 1.9952623149688795),  # 10**(3/10) = 10**0.3
    ],
)
def test_real_scalar(z, expected):
    assert db10_2_mag(z) == pytest.approx(expected, rel=1e-12)


def test_real_array():
    z = np.array([-20.0, 0.0, 10.0, 40.0])
    # 10**-2, 10**0, 10**1, 10**4
    expected = np.array([0.01, 1.0, 10.0, 10000.0])
    np.testing.assert_allclose(db10_2_mag(z), expected, rtol=1e-12)


def test_integer_array_with_negative_values():
    z = np.array([-10, 0, 10])
    # 10**-1, 10**0, 10**1
    expected = np.array([0.1, 1.0, 10.0])
    np.testing.assert_allclose(db10_2_mag(z), expected, rtol=1e-12)


def test_list_input():
    # array_like includes lists: 10**0, 10**1, 10**2
    expected = np.array([1.0, 10.0, 100.0])
    np.testing.assert_allclose(db10_2_mag([0, 10, 20]), expected, rtol=1e-12)


def test_two_dimensional_array_keeps_shape():
    z = np.array([[0.0, 10.0], [20.0, -10.0]])
    # 10**0, 10**1; 10**2, 10**-1
    expected = np.array([[1.0, 10.0], [100.0, 0.1]])
    result = db10_2_mag(z)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_complex_quarter_turn():
    z = 1j * 5 * np.pi / np.log(10)
    # 10**(z/10) = exp(z*ln(10)/10) = exp(1j*pi/2) = 1j
    np.testing.assert_allclose(db10_2_mag(z), 1j, rtol=0, atol=1e-12)


def test_complex_with_real_and_imaginary_parts():
    z = 10 + 1j * 10 * np.pi / np.log(10)
    # 10**1 * exp(1j*pi) = -10
    np.testing.assert_allclose(db10_2_mag(z), -10 + 0j, rtol=0, atol=1e-11)


def test_complex_array():
    z = np.array([
        0 + 0j,
        20 + 1j * 5 * np.pi / np.log(10),
        -10 - 1j * 5 * np.pi / np.log(10),
    ])
    # 1; 10**2 * exp(1j*pi/2) = 100j; 10**-1 * exp(-1j*pi/2) = -0.1j
    expected = np.array([1 + 0j, 100j, -0.1j])
    np.testing.assert_allclose(db10_2_mag(z), expected, rtol=0, atol=1e-11)


def test_input_array_is_not_modified():
    z = np.array([0.0, 10.0, 20.0])
    db10_2_mag(z)
    # a conversion returns a new value, so z stays [0, 10, 20]
    np.testing.assert_array_equal(z, np.array([0.0, 10.0, 20.0]))


# LOOKS WRONG: "Convert dB to linear magnitude" with 10**(z/10), I would expect "linear power ratio", since an amplitude magnitude is conventionally 10**(z/20).
# LOOKS WRONG: the result is called a "magnitude" but z may be complex, I would expect a real input, since 10**(z/10) is generally complex when z is.
