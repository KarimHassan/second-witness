import numpy as np
import pytest

from windpowerlib.wind_speed import hellman


def test_default_exponent_is_one_seventh():
    # ratio 1280/10 = 128 = 2**7, so 128**(1/7) = 2; [4, 6] * 2 = [8, 12]
    result = hellman(np.array([4.0, 6.0]), 10, 1280)
    np.testing.assert_allclose(result, [8.0, 12.0], rtol=1e-12)


def test_default_exponent_typical_heights():
    # 5 * (100/10)**(1/7) = 5 * 1.3894954944 = 6.947477472
    result = hellman(np.array([5.0]), 10, 100)
    np.testing.assert_allclose(result, [6.947477472], rtol=1e-9)


def test_explicit_exponent():
    # [3, 7] * (40/10)**0.5 = [3, 7] * 2 = [6, 14]
    result = hellman(np.array([3.0, 7.0]), 10, 40, hellman_exponent=0.5)
    np.testing.assert_allclose(result, [6.0, 14.0], rtol=1e-12)


def test_explicit_offshore_exponent():
    # (5120/10)**(1/9) = 512**(1/9) = 2; 5 * 2 = 10
    result = hellman(np.array([5.0]), 10, 5120, hellman_exponent=1 / 9)
    np.testing.assert_allclose(result, [10.0], rtol=1e-12)


def test_roughness_length_exponent():
    # alpha = 1/ln(100/0.1) = 1/ln(1000)
    # 10**alpha = exp(ln(10)/ln(1000)) = exp(1/3) = 1.3956124251
    # 5 * 1.3956124251 = 6.9780621254
    result = hellman(np.array([5.0]), 10, 100, roughness_length=0.1)
    np.testing.assert_allclose(result, [6.9780621254], rtol=1e-9)


def test_roughness_length_array():
    # z0 = 0.1: 5 * exp(1/3) = 6.9780621254
    # z0 = 1.0: alpha = 1/ln(100), 10**alpha = exp(1/2) = 1.6487212707
    #           5 * 1.6487212707 = 8.2436063535
    result = hellman(
        np.array([5.0, 5.0]), 10, 100, roughness_length=np.array([0.1, 1.0])
    )
    np.testing.assert_allclose(result, [6.9780621254, 8.2436063535], rtol=1e-9)


def test_explicit_exponent_takes_precedence_over_roughness_length():
    # exponent given, so z0 is not used: 3 * (40/10)**0.5 = 6
    result = hellman(
        np.array([3.0]), 10, 40, roughness_length=0.1, hellman_exponent=0.5
    )
    np.testing.assert_allclose(result, [6.0], rtol=1e-12)


def test_same_height_returns_input():
    # (80/80)**alpha = 1
    wind_speed = np.array([2.5, 9.0, 14.0])
    result = hellman(wind_speed, 80, 80)
    np.testing.assert_allclose(result, wind_speed, rtol=1e-12)


def test_extrapolation_downwards():
    # (10/1280)**(1/7) = (1/128)**(1/7) = 0.5; 8 * 0.5 = 4
    result = hellman(np.array([8.0]), 1280, 10)
    np.testing.assert_allclose(result, [4.0], rtol=1e-12)


@pytest.mark.parametrize("unit_factor", [1.0, 100.0])
def test_result_independent_of_common_length_unit(unit_factor):
    # all lengths scaled alike, ratios unchanged: 5 * exp(1/3) = 6.9780621254
    result = hellman(
        np.array([5.0]),
        10 * unit_factor,
        100 * unit_factor,
        roughness_length=0.1 * unit_factor,
    )
    np.testing.assert_allclose(result, [6.9780621254], rtol=1e-9)


# LOOKS WRONG: alpha = 1/ln(hub_height/z0), where I would expect the height in this approximation to be a reference or mean height between h_data and h_hub (e.g. sqrt(h_data*h_hub)), because matching the logarithmic profile over that interval needs an intermediate height, so using hub height gives a smaller exponent when extrapolating upwards; check against the cited pages.
# LOOKS WRONG: the parameter text says alpha = 1/ln(hub_height/z0) if roughness_length is given and hellman_exponent is None, "otherwise 1/7", where I would expect 1/7 only when both are None, because read literally it replaces a user-supplied exponent with 1/7.
# LOOKS WRONG: the Notes require `obstacle_height` to share the unit of the other lengths, where I would expect no mention of it, because this function has no such parameter.
