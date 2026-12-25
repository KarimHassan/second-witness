import numpy as np
import pytest

from skrf.mathFunctions import feet_2_meter


def test_default_is_one_foot():
    # 1 ft * 0.3048 m/ft = 0.3048 m
    assert feet_2_meter() == pytest.approx(0.3048, rel=1e-12)


def test_one_foot_explicit():
    # 1 * 0.3048 = 0.3048
    assert feet_2_meter(1) == pytest.approx(0.3048, rel=1e-12)


def test_integer_input():
    # 10 * 0.3048 = 3.048
    assert feet_2_meter(10) == pytest.approx(3.048, rel=1e-12)


def test_float_input():
    # 2.5 * 0.3048 = 0.762
    assert feet_2_meter(2.5) == pytest.approx(0.762, rel=1e-12)


def test_large_value():
    # 5280 * 0.3048 = 1609.344
    assert feet_2_meter(5280) == pytest.approx(1609.344, rel=1e-12)


def test_small_value():
    # 0.001 * 0.3048 = 0.0003048
    assert feet_2_meter(0.001) == pytest.approx(0.0003048, rel=1e-12)


def test_negative_value():
    # -3 * 0.3048 = -0.9144
    assert feet_2_meter(-3) == pytest.approx(-0.9144, rel=1e-12)


def test_keyword_argument():
    # 100 * 0.3048 = 30.48
    assert feet_2_meter(feet=100) == pytest.approx(30.48, rel=1e-12)


def test_array_input():
    # 0 * 0.3048 = 0; 1 * 0.3048 = 0.3048; 3 * 0.3048 = 0.9144; 1000 * 0.3048 = 304.8
    result = feet_2_meter(np.array([0.0, 1.0, 3.0, 1000.0]))
    np.testing.assert_allclose(result, [0.0, 0.3048, 0.9144, 304.8], rtol=1e-12)


def test_2d_array_keeps_shape():
    # 1 * 0.3048 = 0.3048; 2 * 0.3048 = 0.6096; 3 * 0.3048 = 0.9144; 4 * 0.3048 = 1.2192
    result = feet_2_meter(np.array([[1, 2], [3, 4]]))
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, [[0.3048, 0.6096], [0.9144, 1.2192]], rtol=1e-12)


def test_input_array_not_modified():
    # converting returns a value; the caller's lengths in feet stay 1.0 and 2.0
    feet = np.array([1.0, 2.0])
    result = feet_2_meter(feet)
    # 1 * 0.3048 = 0.3048; 2 * 0.3048 = 0.6096
    np.testing.assert_allclose(result, [0.3048, 0.6096], rtol=1e-12)
    np.testing.assert_array_equal(feet, [1.0, 2.0])
