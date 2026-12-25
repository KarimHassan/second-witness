import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.tlineFunctions import zl_2_total_loss


@pytest.mark.parametrize("zl", [100.0, 30 + 40j, 5 - 200j])
def test_zero_length_line_has_unit_total_loss(zl):
    # theta=0: R_in = R_L and |cosh 0 + (zl/z0) sinh 0|^2 = 1, so TL = 1
    assert_allclose(zl_2_total_loss(50.0, zl, 0.0), 1.0, rtol=1e-12)


@pytest.mark.parametrize("theta", [0.5, 0.2 + 1.3j])
def test_matched_load_gives_exponential_of_twice_attenuation(theta):
    # zl=z0: R_in/R_L = 1 and |cosh t + sinh t|^2 = |e^t|^2 = e^(2 Re t)
    expected = np.exp(2 * np.real(theta))
    assert_allclose(zl_2_total_loss(50.0, 50.0, theta), expected, rtol=1e-12)


@pytest.mark.parametrize("zl", [100.0, 10.0, 30 + 40j, 75 - 120j])
def test_lossless_line_has_unit_total_loss(zl):
    # theta = j*0.7 is lossless: input power equals load power, so TL = 1
    assert_allclose(zl_2_total_loss(50.0, zl, 0.7j), 1.0, rtol=1e-12)


def test_lossless_quarter_wave():
    # Z_in = 50^2/100 = 25; |0 + 2j|^2 = 4; TL = (25/100)*4 = 1
    assert_allclose(zl_2_total_loss(50.0, 100.0, 1j * np.pi / 2), 1.0, rtol=1e-12)


def test_real_theta_high_impedance_load():
    # theta=ln2: cosh=1.25, sinh=0.75, tanh=0.6
    # Z_in = 50*(100+30)/(50+60) = 650/11; |1.25+2*0.75|^2 = 121/16
    # TL = (6.5/11)*(121/16) = 4.46875
    assert_allclose(zl_2_total_loss(50.0, 100.0, np.log(2)), 4.46875, rtol=1e-12)


def test_real_theta_low_impedance_load():
    # Z_in = 50*(25+30)/(50+15) = 550/13; |1.25+0.5*0.75|^2 = 169/64
    # TL = (22/13)*(169/64) = 4.46875
    assert_allclose(zl_2_total_loss(50.0, 25.0, np.log(2)), 4.46875, rtol=1e-12)


def test_complex_load_and_complex_theta():
    # theta=ln2+j*pi/2: cosh=0.75j, sinh=1.25j, tanh=5/3; zl/z0 = 1+j
    # Z_in/z0 = (8+3j)/(8+5j) = (79-16j)/89, so R_in/R_L = 79/89
    # |0.75j+(1+j)*1.25j|^2 = 2^2+1.25^2 = 89/16
    # TL = (79/89)*(89/16) = 4.9375
    theta = np.log(2) + 1j * np.pi / 2
    assert_allclose(zl_2_total_loss(50.0, 50 + 50j, theta), 4.9375, rtol=1e-12)


def test_complex_characteristic_impedance():
    # z0=50-50j, zl=100: zl/z0 = 1+j; theta=ln2
    # Z_in = z0*(8+5j)/(8+3j) = 50*(95-63j)/73, so R_in/R_L = 47.5/73
    # |1.25+(1+j)*0.75|^2 = 2^2+0.75^2 = 73/16
    # TL = (47.5/73)*(73/16) = 2.96875
    assert_allclose(zl_2_total_loss(50 - 50j, 100.0, np.log(2)), 2.96875, rtol=1e-12)


def test_matched_complex_characteristic_impedance():
    # zl=z0: R_in/R_L = 1, TL = |e^0.5|^2 = e^1
    assert_allclose(zl_2_total_loss(50 - 5j, 50 - 5j, 0.5), np.e, rtol=1e-12)


def test_result_is_real():
    # R_in/R_L and a squared magnitude are both real
    result = zl_2_total_loss(50.0, 30 + 40j, 0.3 + 0.8j)
    assert_allclose(np.imag(result), 0.0, atol=1e-12)


def test_array_theta():
    # matched load: TL = e^(2*alpha) = [1, e^0.2, e^1]
    theta = np.array([0.0, 0.1 + 1j, 0.5 + 2j])
    expected = np.array([1.0, np.exp(0.2), np.e])
    assert_allclose(zl_2_total_loss(50.0, 50.0, theta), expected, rtol=1e-12)


def test_array_load():
    # theta=ln2: both loads give 4.46875 (arithmetic in the scalar tests above)
    zl = np.array([100.0, 25.0])
    expected = np.array([4.46875, 4.46875])
    assert_allclose(zl_2_total_loss(50.0, zl, np.log(2)), expected, rtol=1e-12)


# LOOKS WRONG: theta is called "electrical length (may be complex)", I would expect "complex propagation length gamma*l = alpha*l + j*beta*l", because cosh(theta) in the formula needs the phase beta*l in the imaginary part, while electrical length usually means the real value beta*l.
