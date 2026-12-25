import numpy as np
import pytest

from skrf.mathFunctions import db_2_magnitude


@pytest.mark.parametrize(
    "db, expected",
    [
        (0, 1.0),                         # 10**(0/20) = 10**0 = 1
        (20, 10.0),                       # 10**(20/20) = 10**1 = 10
        (40, 100.0),                      # 10**(40/20) = 10**2 = 100
        (-20, 0.1),                       # 10**(-20/20) = 10**-1 = 0.1
        (-60, 0.001),                     # 10**(-60/20) = 10**-3 = 0.001
        (10, 3.1622776601683795),         # 10**(10/20) = sqrt(10)
        (3.0, 1.4125375446227544),        # 10**(3/20) = 10**0.15
        (20 * np.log10(2), 2.0),          # 10**(20*log10(2)/20) = 2
        (-20 * np.log10(2), 0.5),         # 10**(-log10(2)) = 1/2
    ],
)
def test_real_scalar(db, expected):
    assert db_2_magnitude(db) == pytest.approx(expected, rel=1e-12)


def test_numpy_array():
    z = np.array([-40.0, -20.0, 0.0, 20.0, 40.0])
    # 10**(z/20) = 10**[-2, -1, 0, 1, 2]
    expected = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    result = db_2_magnitude(z)
    assert result.shape == z.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_two_dimensional_array():
    z = np.array([[0.0, 20.0], [-20.0, 40.0]])
    # 10**(z/20) = 10**[[0, 1], [-1, 2]]
    expected = np.array([[1.0, 10.0], [0.1, 100.0]])
    result = db_2_magnitude(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_list_input():
    # 10**([0, 20, -20]/20) = [1, 10, 0.1]
    result = db_2_magnitude([0, 20, -20])
    np.testing.assert_allclose(result, [1.0, 10.0, 0.1], rtol=1e-12)


def test_purely_imaginary_scalar():
    # 10**(20j/20) = 10**j = exp(j*ln(10)) = cos(ln(10)) + j*sin(ln(10))
    expected = np.cos(np.log(10)) + 1j * np.sin(np.log(10))
    result = db_2_magnitude(20j)
    assert result == pytest.approx(expected, rel=1e-12)


def test_complex_scalar():
    # 10**((20+20j)/20) = 10**1 * 10**j = 10*(cos(ln(10)) + j*sin(ln(10)))
    expected = 10 * (np.cos(np.log(10)) + 1j * np.sin(np.log(10)))
    result = db_2_magnitude(20 + 20j)
    assert result == pytest.approx(expected, rel=1e-12)


def test_complex_array():
    z = np.array([0 + 0j, -20 + 20j, 40 - 20j])
    phase = np.log(10)
    expected = np.array(
        [
            1.0 + 0j,                                   # 10**0 = 1
            0.1 * (np.cos(phase) + 1j * np.sin(phase)),  # 10**-1 * 10**j
            100 * (np.cos(phase) - 1j * np.sin(phase)),  # 10**2 * 10**-j
        ]
    )
    np.testing.assert_allclose(db_2_magnitude(z), expected, rtol=1e-12)


def test_input_array_not_modified():
    z = np.array([0.0, 20.0])
    original = z.copy()
    db_2_magnitude(z)
    np.testing.assert_array_equal(z, original)


# LOOKS WRONG: z is described as "A complex number" and the result as "linear magnitude", I would expect a real dB value as input, because 10**(z/20) of a complex z is generally complex and so is not a magnitude.
