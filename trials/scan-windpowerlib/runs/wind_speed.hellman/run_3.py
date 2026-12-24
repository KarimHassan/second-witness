import numpy as np
import pytest

from windpowerlib.wind_speed import hellman


def test_default_exponent_is_one_seventh_exact_case():
    result = hellman(np.array([4.0, 7.5]), 2.0, 256.0)
    # 4.0 * (256/2)^(1/7) = 4.0 * 128^(1/7) = 4.0 * 2 = 8.0
    # 7.5 * 2 = 15.0
    np.testing.assert_allclose(result, np.array([8.0, 15.0]), rtol=1e-12)


def test_default_exponent_typical_heights():
    result = hellman(np.array([5.0]), 10.0, 100.0)
    # 5.0 * 10^(1/7) = 5.0 * 1.3894954944 = 6.9474774719
    np.testing.assert_allclose(result, np.array([6.9474774719]), rtol=1e-9)


def test_explicit_exponent_is_used():
    result = hellman(
        np.array([3.0, 6.0]), 10.0, 80.0, hellman_exponent=1.0 / 3.0
    )
    # (80/10)^(1/3) = 8^(1/3) = 2; 3*2 = 6, 6*2 = 12
    np.testing.assert_allclose(result, np.array([6.0, 12.0]), rtol=1e-12)


def test_explicit_offshore_exponent():
    result = hellman(np.array([9.0]), 1.0, 512.0, hellman_exponent=1.0 / 9.0)
    # 9.0 * 512^(1/9) = 9.0 * 2 = 18.0
    np.testing.assert_allclose(result, np.array([18.0]), rtol=1e-12)


def test_explicit_zero_exponent_leaves_speed_unchanged():
    result = hellman(np.array([3.0, 8.0]), 10.0, 100.0, hellman_exponent=0.0)
    # v * (100/10)^0 = v
    np.testing.assert_allclose(result, np.array([3.0, 8.0]), rtol=1e-12)


def test_exponent_from_scalar_roughness_length():
    result = hellman(np.array([5.0]), 10.0, 100.0, roughness_length=0.1)
    # alpha = 1/ln(100/0.1) = 1/ln(1000) = 1/(3 ln 10)
    # 10^alpha = exp(ln 10 / (3 ln 10)) = exp(1/3) = 1.3956124251
    # 5.0 * 1.3956124251 = 6.9780621254
    np.testing.assert_allclose(result, np.array([6.9780621254]), rtol=1e-9)


def test_roughness_exponent_uses_hub_height_in_logarithm():
    z0 = 100.0 * np.exp(-5.0)
    result = hellman(np.array([4.0]), 3.125, 100.0, roughness_length=z0)
    # alpha = 1/ln(100/z0) = 1/5
    # 4.0 * (100/3.125)^(1/5) = 4.0 * 32^(1/5) = 4.0 * 2 = 8.0
    np.testing.assert_allclose(result, np.array([8.0]), rtol=1e-12)


def test_exponent_from_roughness_length_array():
    z0 = 100.0 * np.exp(np.array([-5.0, -10.0]))
    result = hellman(
        np.array([4.0, 4.0]), 3.125, 100.0, roughness_length=z0
    )
    # alpha = [1/5, 1/10]; ratio = 100/3.125 = 32
    # 4.0 * 32^(1/5) = 8.0
    # 4.0 * 32^(1/10) = 4.0 * sqrt(2) = 5.6568542495
    np.testing.assert_allclose(result, np.array([8.0, 5.6568542495]), rtol=1e-9)


def test_explicit_exponent_takes_precedence_over_roughness_length():
    result = hellman(
        np.array([3.0]),
        10.0,
        80.0,
        roughness_length=0.1,
        hellman_exponent=1.0 / 3.0,
    )
    # roughness length is only used if the exponent is None
    # 3.0 * 8^(1/3) = 6.0
    np.testing.assert_allclose(result, np.array([6.0]), rtol=1e-12)


def test_downward_extrapolation():
    result = hellman(np.array([10.0]), 256.0, 2.0)
    # 10.0 * (2/256)^(1/7) = 10.0 * (1/128)^(1/7) = 10.0 / 2 = 5.0
    np.testing.assert_allclose(result, np.array([5.0]), rtol=1e-12)


@pytest.mark.parametrize("exponent", [None, 0.2])
def test_same_height_returns_input(exponent):
    result = hellman(
        np.array([2.0, 11.0]), 90.0, 90.0, hellman_exponent=exponent
    )
    # v * (90/90)^alpha = v
    np.testing.assert_allclose(result, np.array([2.0, 11.0]), rtol=1e-12)


def test_numpy_input_returns_numpy_array_of_same_shape():
    wind_speed = np.array([1.0, 2.0, 3.0])
    result = hellman(wind_speed, 10.0, 100.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)


# LOOKS WRONG: "otherwise `hellman_exponent` = 1/7" after "If given and `hellman_exponent` is None", expected 1/7 only when both are None, since as written a user-supplied exponent would be replaced by 1/7.
# LOOKS WRONG: alpha = 1/ln(h_hub/z_0), expected the logarithm to use a representative height of the layer such as sqrt(h_hub*h_data), since a power law fitted to the logarithmic profile between two heights depends on both; please check against the cited pages.
# LOOKS WRONG: the Notes require `obstacle_height` to share the unit of the other lengths, expected no mention of it, since this function has no such parameter.
