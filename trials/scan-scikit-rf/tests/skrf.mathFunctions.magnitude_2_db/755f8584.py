import numpy as np
import pytest

from skrf.mathFunctions import magnitude_2_db


@pytest.mark.parametrize(
    "z, expected",
    [
        (1.0, 0.0),                     # 20*log10(1) = 20*0 = 0
        (10.0, 20.0),                   # 20*log10(10) = 20*1 = 20
        (100.0, 40.0),                  # 20*log10(100) = 20*2 = 40
        (0.1, -20.0),                   # 20*log10(0.1) = 20*(-1) = -20
        (0.001, -60.0),                 # 20*log10(0.001) = 20*(-3) = -60
        (2.0, 6.020599913279624),       # 20*log10(2) = 20*0.3010299956639812
        (0.5, -6.020599913279624),      # 20*log10(0.5) = 20*(-0.3010299956639812)
    ],
)
def test_positive_real_scalars(z, expected):
    assert magnitude_2_db(z) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "z, expected",
    [
        (-10.0, 20.0),                  # |-10| = 10, 20*log10(10) = 20
        (10j, 20.0),                    # |10j| = 10, 20*log10(10) = 20
        (-0.1j, -20.0),                 # |-0.1j| = 0.1, 20*log10(0.1) = -20
        (3 + 4j, 13.979400086720377),   # |3+4j| = 5, 20*log10(5) = 20*0.6989700043360188
        (1 + 1j, 3.010299956639812),    # |1+1j| = sqrt(2), 20*log10(sqrt(2)) = 10*log10(2)
        (-6 - 8j, 20.0),                # |-6-8j| = 10, 20*log10(10) = 20
    ],
)
def test_negative_and_complex_scalars_use_modulus(z, expected):
    assert magnitude_2_db(z) == pytest.approx(expected, abs=1e-12)


def test_array_is_converted_elementwise():
    z = np.array([1.0, -10.0, 100j, 3 + 4j])
    # 20*log10(1)=0, 20*log10(10)=20, 20*log10(100)=40, 20*log10(5)=13.979400086720377
    expected = np.array([0.0, 20.0, 40.0, 13.979400086720377])
    result = magnitude_2_db(z)
    assert result.shape == (4,)
    assert np.isrealobj(result)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_two_dimensional_array_keeps_shape():
    z = np.array([[1.0, 10.0], [0.1, 0.01]])
    # 20*0=0, 20*1=20, 20*(-1)=-20, 20*(-2)=-40
    expected = np.array([[0.0, 20.0], [-20.0, -40.0]])
    result = magnitude_2_db(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_list_input():
    # 20*log10(1)=0, 20*log10(10)=20, 20*log10(1000)=60
    result = magnitude_2_db([1.0, 10.0, 1000.0])
    np.testing.assert_allclose(result, [0.0, 20.0, 60.0], rtol=0, atol=1e-12)


def test_input_array_is_not_modified():
    z = np.array([1.0, -10.0, np.nan])
    original = z.copy()
    magnitude_2_db(z)
    np.testing.assert_array_equal(z, original)


def test_nan_is_replaced_by_default():
    result = magnitude_2_db(np.array([10.0, np.nan, 0.1]))
    assert not np.isnan(result[1])
    # 20*log10(10)=20, 20*log10(0.1)=-20
    np.testing.assert_allclose(result[[0, 2]], [20.0, -20.0], rtol=0, atol=1e-12)


def test_nan_is_kept_when_zero_nan_is_false():
    result = magnitude_2_db(np.array([10.0, np.nan, 0.1]), zero_nan=False)
    assert np.isnan(result[1])
    # 20*log10(10)=20, 20*log10(0.1)=-20
    np.testing.assert_allclose(result[[0, 2]], [20.0, -20.0], rtol=0, atol=1e-12)


def test_zero_nan_false_does_not_change_ordinary_values():
    # |3+4j| = 5, 20*log10(5) = 13.979400086720377
    result = magnitude_2_db(3 + 4j, zero_nan=False)
    assert result == pytest.approx(13.979400086720377, abs=1e-12)


# NOT SETTLED: "Replace NaN with zero" does not say whether the zero replaces a NaN input (giving -inf or a very negative dB) or a NaN output (giving 0 dB); which is intended?
