import numpy as np
import pytest

from skrf.tlineFunctions import load_impedance_2_reflection_coefficient_at_theta as gamma_at_theta


@pytest.mark.parametrize(
    "z0, zl, expected",
    [
        (50.0, 100.0, 1 / 3),          # (100-50)/(100+50) = 50/150
        (50.0, 25.0, -1 / 3),          # (25-50)/(25+50) = -25/75
        (75.0, 50.0, -0.2),            # (50-75)/(50+75) = -25/125
        (50.0, 0.0, -1.0),             # short: (0-50)/(0+50)
        (50.0, 50j, 1j),               # (-50+50j)/(50+50j) = j
        (50.0, -50j, -1j),             # (-50-50j)/(50-50j) = -j
        (50.0, 50 + 100j, 0.5 + 0.5j), # 100j/(100+100j) = j/(1+j) = (1+j)/2
    ],
)
def test_zero_length_gives_load_reflection_coefficient(z0, zl, expected):
    assert gamma_at_theta(z0, zl, 0.0) == pytest.approx(expected)


def test_zero_length_with_complex_characteristic_impedance():
    # z0 = 50-50j, zl = 50+50j: (zl-z0)/(zl+z0) = 100j/100 = j
    assert gamma_at_theta(50 - 50j, 50 + 50j, 0.0) == pytest.approx(1j)


@pytest.mark.parametrize("theta", [0.0, 0.7, -1.3, 0.4j, 0.2 + 0.9j])
def test_matched_load_has_no_reflection_at_any_length(theta):
    # (50-50)/(50+50) = 0, and moving along the line cannot create a reflection
    assert gamma_at_theta(50.0, 50.0, theta) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("a, b", [(0.3, 0.5), (0.4j, 1.1j), (0.1 + 0.2j, 0.3 - 0.7j)])
def test_successive_line_sections_compose(a, b):
    # Each section applies a length-dependent factor to the load value 1/3, so
    # Gamma(a+b) = Gamma(a) * Gamma(b) / (1/3)
    combined = gamma_at_theta(50.0, 100.0, a + b)
    expected = gamma_at_theta(50.0, 100.0, a) * gamma_at_theta(50.0, 100.0, b) * 3
    assert combined == pytest.approx(expected)


@pytest.mark.parametrize("theta", [0.6, 0.8j, 0.25 + 0.5j])
def test_length_factor_is_independent_of_load(theta):
    # Gamma(theta)/Gamma(0) depends only on the line:
    # Gamma(0) = 1/3 for zl=100 and j for zl=50j
    factor_resistive = gamma_at_theta(50.0, 100.0, theta) / (1 / 3)
    factor_reactive = gamma_at_theta(50.0, 50j, theta) / 1j
    assert factor_resistive == pytest.approx(factor_reactive)


@pytest.mark.parametrize("theta", [0.6, 0.8j, 0.25 + 0.5j])
def test_opposite_lengths_cancel(theta):
    # The factors for +theta and -theta multiply to 1: (1/3)*(1/3) = 1/9
    product = gamma_at_theta(50.0, 100.0, theta) * gamma_at_theta(50.0, 100.0, -theta)
    assert product == pytest.approx(1 / 9)


def test_array_load_impedance():
    zl = np.array([100.0, 25.0, 50.0])
    # 50/150 = 1/3, -25/75 = -1/3, 0/100 = 0
    np.testing.assert_allclose(gamma_at_theta(50.0, zl, 0.0), [1 / 3, -1 / 3, 0.0], atol=1e-12)


def test_array_characteristic_impedance():
    z0 = np.array([50.0, 100.0, 300.0])
    # 50/150 = 1/3, 0/200 = 0, -200/400 = -0.5
    np.testing.assert_allclose(gamma_at_theta(z0, 100.0, 0.0), [1 / 3, 0.0, -0.5], atol=1e-12)


def test_array_theta_matches_scalar_calls():
    theta = np.array([0.0, 0.3, 0.9])
    result = gamma_at_theta(50.0, 100.0, theta)
    expected = [gamma_at_theta(50.0, 100.0, t) for t in theta]
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: whether theta is the phase length beta*l (Gamma_L*exp(-2j*theta)) or the propagation length gamma*l = (alpha+j*beta)*l (Gamma_L*exp(-2*theta)); which is it, and for complex theta which sign of the imaginary or real part means loss?
