import numpy as np
import pytest

from skrf.tlineFunctions import reflection_coefficient_2_input_impedance_at_theta as zin_at_theta

THETAS = [0.0, 0.3, 1.1, 0.2 + 0.7j, -0.4 + 0.1j]


def _gamma_from_z(zin, z0):
    # inverse of zin = z0 (1 + G) / (1 - G)
    return (zin - z0) / (zin + z0)


@pytest.mark.parametrize(
    "z0, gamma0, expected",
    [
        (50, 0.5, 150),  # 50*(1.5)/(0.5) = 150
        (50, -0.5, 50 / 3),  # 50*(0.5)/(1.5) = 50/3
        (75, 0.2, 112.5),  # 75*(1.2)/(0.8) = 112.5
        (50, 0.5j, 30 + 40j),  # 50*(1+0.5j)/(1-0.5j) = 50*(0.75+1j)/1.25 = 30+40j
        (50 - 10j, 0.5, 150 - 30j),  # (50-10j)*1.5/0.5 = (50-10j)*3
        (50, -1.0, 0),  # short: 50*0/2 = 0
    ],
)
def test_zero_length_gives_load_impedance(z0, gamma0, expected):
    result = zin_at_theta(z0, gamma0, 0.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("z0", [50, 75, 50 - 10j])
def test_matched_load_gives_z0_at_any_length(z0, theta):
    # G0 = 0 stays 0 at any length, so zin = z0*(1+0)/(1-0) = z0
    result = zin_at_theta(z0, 0.0, theta)
    np.testing.assert_allclose(result, z0, rtol=1e-12)


def test_array_gamma_at_zero_length():
    gamma0 = np.array([0.0, 0.5, -0.5, 0.5j])
    # 50*1/1, 50*1.5/0.5, 50*0.5/1.5, 50*(0.75+1j)/1.25
    expected = np.array([50, 150, 50 / 3, 30 + 40j])
    result = zin_at_theta(50, gamma0, 0.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_z0_at_zero_length():
    z0 = np.array([25.0, 50.0, 100.0])
    # z0*1.5/0.5 = 3*z0
    expected = np.array([75.0, 150.0, 300.0])
    result = zin_at_theta(z0, 0.5, 0.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_theta_matches_scalar_calls():
    theta = np.array(THETAS)
    result = zin_at_theta(50, 0.3 + 0.2j, theta)
    expected = np.array([zin_at_theta(50, 0.3 + 0.2j, t) for t in THETAS])
    assert np.shape(result) == theta.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_nonzero_length_transforms_mismatched_load():
    # zin(0) = 150; a nonzero length must rotate and/or attenuate G0 = 0.5
    result = zin_at_theta(50, 0.5, 0.3)
    assert not np.isclose(result, 150)


@pytest.mark.parametrize("theta", THETAS)
def test_length_factor_independent_of_load_and_z0(theta):
    # G(theta) = G0 * f(theta), so G(theta)/G0 depends only on theta
    g_a, g_b = 0.5, -0.2 + 0.3j
    factor_a = _gamma_from_z(zin_at_theta(50, g_a, theta), 50) / g_a
    factor_b = _gamma_from_z(zin_at_theta(75, g_b, theta), 75) / g_b
    np.testing.assert_allclose(factor_a, factor_b, rtol=1e-10)


@pytest.mark.parametrize("theta1, theta2", [(0.3, 0.5), (0.2 + 0.4j, -0.1 + 0.6j)])
def test_cascaded_lengths_add(theta1, theta2):
    # the load seen through theta1 and then theta2 equals the load seen through theta1+theta2
    z0, gamma0 = 50, 0.4 - 0.3j
    gamma1 = _gamma_from_z(zin_at_theta(z0, gamma0, theta1), z0)
    cascaded = zin_at_theta(z0, gamma1, theta2)
    direct = zin_at_theta(z0, gamma0, theta1 + theta2)
    np.testing.assert_allclose(cascaded, direct, rtol=1e-10)


# LOOKS WRONG: the Parameters section names the argument "Gamma", but the signature names it "Gamma0"; the documentation should say "Gamma0", since a caller passing Gamma= by keyword would not match the signature.

# NOT SETTLED: the definition of complex "theta": is it beta*l (lossless is real, G = Gamma0*exp(-2j*theta)) or gamma*l = (alpha+j*beta)*l (lossless is imaginary, G = Gamma0*exp(-2*theta))? No test here fixes the value at nonzero theta, so these tests cannot detect a wrong choice or sign; its author should state the formula and whether theta is in radians.
