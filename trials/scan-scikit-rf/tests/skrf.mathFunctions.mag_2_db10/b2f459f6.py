import numpy as np
import pytest

from skrf.mathFunctions import mag_2_db10


@pytest.mark.parametrize(
    "z, expected",
    [
        (1.0, 0.0),  # 10*log10(1) = 10*0 = 0
        (10.0, 10.0),  # 10*log10(10) = 10*1 = 10
        (100.0, 20.0),  # 10*log10(100) = 10*2 = 20
        (0.1, -10.0),  # 10*log10(0.1) = 10*(-1) = -10
        (0.001, -30.0),  # 10*log10(1e-3) = 10*(-3) = -30
        (2.0, 3.010299956639812),  # 10*log10(2) = 10*0.3010299956639812
        (0.5, -3.010299956639812),  # 10*log10(0.5) = -10*log10(2)
    ],
)
def test_real_scalar(z, expected):
    assert mag_2_db10(z) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "z, expected",
    [
        (-10.0, 10.0),  # |-10| = 10, 10*log10(10) = 10
        (10j, 10.0),  # |10j| = 10, 10*log10(10) = 10
        (-100j, 20.0),  # |-100j| = 100, 10*log10(100) = 20
        (3 + 4j, 6.989700043360188),  # |3+4j| = 5, 10*log10(5) = 10*0.6989700043360188
        (-6 - 8j, 10.0),  # |-6-8j| = 10, 10*log10(10) = 10
        (1 + 1j, 1.5051499783199060),  # |1+1j| = sqrt(2), 10*log10(sqrt(2)) = 5*log10(2)
    ],
)
def test_uses_absolute_value(z, expected):
    assert mag_2_db10(z) == pytest.approx(expected, abs=1e-12)


def test_array_is_converted_elementwise():
    z = np.array([1.0, 10.0, -100.0, 1000j])
    # 10*log10([1, 10, 100, 1000]) = [0, 10, 20, 30]
    expected = np.array([0.0, 10.0, 20.0, 30.0])
    result = mag_2_db10(z)
    assert result.shape == z.shape
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_two_dimensional_array_keeps_shape():
    z = np.array([[1.0, 0.1], [3 + 4j, 100.0]])
    # [[10*log10(1), 10*log10(0.1)], [10*log10(5), 10*log10(100)]]
    expected = np.array([[0.0, -10.0], [6.989700043360188, 20.0]])
    result = mag_2_db10(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_input_array_is_not_modified():
    z = np.array([10.0, np.nan, 3 + 4j])
    original = z.copy()
    mag_2_db10(z)
    np.testing.assert_array_equal(z, original)


def test_nan_is_replaced_with_zero_by_default():
    assert mag_2_db10(np.nan) == 0.0  # NaN replaced with 0


def test_nan_in_array_is_replaced_with_zero():
    z = np.array([10.0, np.nan, 100.0])
    # [10*log10(10), NaN -> 0, 10*log10(100)] = [10, 0, 20]
    np.testing.assert_allclose(mag_2_db10(z, zero_nan=True), [10.0, 0.0, 20.0], atol=1e-12)


def test_nan_is_kept_when_zero_nan_is_false():
    assert np.isnan(mag_2_db10(np.nan, zero_nan=False))  # 10*log10(|NaN|) = NaN


def test_nan_in_array_is_kept_when_zero_nan_is_false():
    z = np.array([10.0, np.nan, 100.0])
    result = mag_2_db10(z, zero_nan=False)
    # [10*log10(10), NaN, 10*log10(100)] = [10, NaN, 20]
    np.testing.assert_allclose(result, [10.0, np.nan, 20.0], atol=1e-12, equal_nan=True)


# LOOKS WRONG: "Convert linear magnitude to dB" uses 10*log10(|z|), whereas an amplitude magnitude would normally take 20*log10(|z|); 10*log10 is correct only if z is a power-like quantity, which the documentation should state.
