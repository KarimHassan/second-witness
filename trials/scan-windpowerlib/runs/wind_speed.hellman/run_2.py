import numpy as np
import pytest

from windpowerlib.wind_speed import hellman


def test_default_exponent_is_one_seventh_exact_ratio():
    v = np.array([3.0, 5.0, 8.0])
    # (1280 / 10) ** (1/7) = 128 ** (1/7) = 2, so v * 2
    expected = np.array([6.0, 10.0, 16.0])
    result = hellman(v, 10, 1280)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_default_exponent_typical_heights():
    v = np.array([5.0])
    # 5 * (100 / 10) ** (1/7) = 5 * 1.3894954943731377 = 6.9474774718656885
    result = hellman(v, 10, 100)
    np.testing.assert_allclose(result, [6.9474774718656885], rtol=1e-10)


def test_explicit_exponent():
    v = np.array([2.0, 7.5])
    # (40 / 10) ** 0.5 = 2, so [2 * 2, 7.5 * 2]
    result = hellman(v, 10, 40, hellman_exponent=0.5)
    np.testing.assert_allclose(result, [4.0, 15.0], rtol=1e-12)


def test_explicit_offshore_exponent():
    v = np.array([6.0])
    # (5120 / 10) ** (1/9) = 512 ** (1/9) = 2, so 6 * 2 = 12
    result = hellman(v, 10, 5120, hellman_exponent=1 / 9)
    np.testing.assert_allclose(result, [12.0], rtol=1e-12)


def test_exponent_from_roughness_length():
    v = np.array([5.0])
    # alpha = 1 / ln(100 / 0.1) = 1 / ln(1000)
    # 10 ** alpha = exp(ln(10) / ln(1000)) = exp(1/3) = 1.3956124250860895
    # 5 * 1.3956124250860895 = 6.978062125430448
    result = hellman(v, 10, 100, roughness_length=0.1)
    np.testing.assert_allclose(result, [6.978062125430448], rtol=1e-10)


def test_roughness_exponent_uses_hub_height():
    v = np.array([3.0])
    z0 = 40 * np.exp(-2)
    # alpha = 1 / ln(40 / z0) = 1 / 2; (40 / 10) ** 0.5 = 2; 3 * 2 = 6
    result = hellman(v, 10, 40, roughness_length=z0)
    np.testing.assert_allclose(result, [6.0], rtol=1e-12)


def test_array_roughness_length_is_applied_elementwise():
    v = np.array([3.0, 5.0])
    z0 = 160 * np.exp(np.array([-2.0, -4.0]))
    # alpha = [1/2, 1/4]; 16 ** alpha = [4, 2]; v * factor = [12, 10]
    result = hellman(v, 10, 160, roughness_length=z0)
    np.testing.assert_allclose(result, [12.0, 10.0], rtol=1e-12)


def test_explicit_exponent_takes_precedence_over_roughness_length():
    v = np.array([3.0])
    # given alpha = 0.25 is used; (160 / 10) ** 0.25 = 2; 3 * 2 = 6
    result = hellman(v, 10, 160, roughness_length=0.1, hellman_exponent=0.25)
    np.testing.assert_allclose(result, [6.0], rtol=1e-12)


def test_hub_below_measurement_height():
    v = np.array([8.0])
    # (10 / 40) ** 0.5 = 0.5; 8 * 0.5 = 4
    result = hellman(v, 40, 10, hellman_exponent=0.5)
    np.testing.assert_allclose(result, [4.0], rtol=1e-12)


def test_equal_heights_leave_wind_speed_unchanged():
    v = np.array([1.0, 4.0, 12.0])
    # (80 / 80) ** (1/7) = 1
    result = hellman(v, 80, 80)
    np.testing.assert_allclose(result, v, rtol=1e-12)


def test_numpy_input_returns_numpy_array_of_same_shape():
    v = np.array([1.0, 2.0, 3.0])
    result = hellman(v, 10, 100)
    assert isinstance(result, np.ndarray)
    assert result.shape == v.shape


def test_input_array_is_not_modified():
    v = np.array([2.0, 4.0])
    hellman(v, 10, 40, hellman_exponent=0.5)
    # the result is returned, so the measured series stays [2, 4]
    np.testing.assert_array_equal(v, np.array([2.0, 4.0]))


# LOOKS WRONG: "otherwise `hellman_exponent` = 1/7" covers every case except "roughness length given and exponent None", I would expect 1/7 only when both are None, because as written it would discard a user-supplied exponent.
# LOOKS WRONG: the Notes require `obstacle_height` to share the unit of the other heights, I would expect it not to be mentioned, because `hellman` has no such parameter.
