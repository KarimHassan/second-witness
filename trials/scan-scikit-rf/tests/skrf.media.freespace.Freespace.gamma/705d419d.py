import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

RTOL = 1e-7


def make_freq():
    return Frequency(1, 3, 3, "ghz")  # 1, 2, 3 GHz


def omega():
    return 2 * np.pi * np.array([1e9, 2e9, 3e9])  # w = 2*pi*f


def k0():
    return omega() / c  # about 20.958, 41.917, 62.875 rad/m


def check(actual, expected):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual.real, expected.real, rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=RTOL, atol=1e-9)


def test_vacuum_is_purely_imaginary_wavenumber():
    # sqrt((j w mu0)(j w eps0)) = j w/c
    check(Freespace(frequency=make_freq()).gamma, 1j * k0())


def test_lossless_dielectric():
    # ep_r = 4: gamma = j*k0*sqrt(4) = 2j*k0
    check(Freespace(frequency=make_freq(), ep_r=4).gamma, 2j * k0())


def test_lossless_magnetic():
    # mu_r = 9: gamma = j*k0*sqrt(9) = 3j*k0
    check(Freespace(frequency=make_freq(), mu_r=9).gamma, 3j * k0())


def test_lossless_dielectric_and_magnetic():
    # gamma = j*k0*sqrt(4*9) = 6j*k0
    check(Freespace(frequency=make_freq(), ep_r=4, mu_r=9).gamma, 6j * k0())


def test_complex_permittivity():
    # |11.9-1.1j| = sqrt(142.82) = 11.95073
    # sqrt(11.9-1.1j) = a - jb, a = sqrt((11.95073+11.9)/2) = 3.453312
    # b = 1.1/(2a) = 0.159267; gamma = j*k0*(a-jb) = k0*(b + ja)
    mag = np.sqrt(11.9**2 + 1.1**2)
    a = np.sqrt((mag + 11.9) / 2)
    b = 1.1 / (2 * a)
    gamma = Freespace(frequency=make_freq(), ep_r=11.9 - 1.1j).gamma
    check(gamma, k0() * (b + 1j * a))


def test_lossy_medium_attenuates_and_propagates_forward():
    gamma = Freespace(frequency=make_freq(), ep_r=11.9 - 1.1j,
                      mu_r=1.1 - 0.1j).gamma
    assert np.all(gamma.real > 0)  # positive real = attenuation
    assert np.all(gamma.imag > 0)  # positive imag = forward propagation


def test_complex_permittivity_and_permeability():
    # gamma = j*k0*sqrt(ep_r*mu_r); principal root has Re > 0, Im < 0
    expected = 1j * k0() * np.sqrt((11.9 - 1.1j) * (1.1 - 0.1j))
    gamma = Freespace(frequency=make_freq(), ep_r=11.9 - 1.1j,
                      mu_r=1.1 - 0.1j).gamma
    check(gamma, expected)


def test_equal_ep_and_mu():
    # sqrt((2-1j)**2) = 2-1j; gamma = j*k0*(2-1j) = k0*(1+2j)
    gamma = Freespace(frequency=make_freq(), ep_r=2 - 1j, mu_r=2 - 1j).gamma
    check(gamma, k0() * (1 + 2j))


def test_electric_loss_tangent():
    # ep_r = 11.9*(1 - 0.1j) = 11.9 - 1.19j
    expected = 1j * k0() * np.sqrt(11.9 - 1.19j)
    gamma = Freespace(frequency=make_freq(), ep_r=11.9, ep_loss_tan=0.1).gamma
    check(gamma, expected)


def test_electric_loss_tangent_ignores_imag_ep_r():
    # imag(ep_r) = -5 is ignored: ep_r = 11.9*(1 - 0.1j)
    expected = 1j * k0() * np.sqrt(11.9 - 1.19j)
    gamma = Freespace(frequency=make_freq(), ep_r=11.9 - 5j,
                      ep_loss_tan=0.1).gamma
    check(gamma, expected)


def test_magnetic_loss_tangent_ignores_imag_mu_r():
    # mu_r = 2*(1 - 0.2j) = 2 - 0.4j
    expected = 1j * k0() * np.sqrt(2 - 0.4j)
    gamma = Freespace(frequency=make_freq(), mu_r=2 - 3j,
                      mu_loss_tan=0.2).gamma
    check(gamma, expected)


def test_zero_loss_tangent_removes_loss():
    # loss tangent 0 is not None: ep_r = 4, mu_r = 1, gamma = 2j*k0
    gamma = Freespace(frequency=make_freq(), ep_r=4 - 2j, ep_loss_tan=0).gamma
    check(gamma, 2j * k0())


def test_frequency_dependent_ep_r():
    # ep_r = 1, 4, 9: gamma = j*k0*[1, 2, 3]
    gamma = Freespace(frequency=make_freq(), ep_r=np.array([1, 4, 9])).gamma
    check(gamma, 1j * k0() * np.array([1, 2, 3]))


@pytest.mark.parametrize("rho", [10.0, np.array([1.0, 10.0, 100.0])])
def test_resistivity_adds_conduction_loss(rho):
    # Y' = 1/rho + j*w*eps0*4, Z' = j*w*mu0
    # at 1 GHz, rho=10: 1/(rho*w*eps0) = 0.1/0.0556325 = 1.797510
    w = omega()
    expected = np.sqrt((1j * w * mu_0) * (1 / rho + 1j * w * epsilon_0 * 4))
    gamma = Freespace(frequency=make_freq(), ep_r=4, rho=rho).gamma
    check(gamma, expected)


def test_good_conductor_limit():
    # gamma -> (1+j)*sqrt(w*mu0/(2*rho))
    # at 1 GHz: sqrt(7895.68/2e-6) = 62831.85
    expected = (1 + 1j) * np.sqrt(omega() * mu_0 / (2 * 1e-6))
    gamma = Freespace(frequency=make_freq(), rho=1e-6).gamma
    np.testing.assert_allclose(gamma, expected, rtol=1e-6)


def test_port_and_override_impedance_do_not_change_gamma():
    # gamma depends on the medium, so ep_r = 4 still gives 2j*k0
    media = Freespace(frequency=make_freq(), ep_r=4, z0_port=50,
                      z0_override=75)
    check(media.gamma, 2j * k0())


# LOOKS WRONG: `rho` is described as the resistivity of the conductor walls, I would expect the resistivity of the medium, since a plane wave in free space has no walls and `ep_with_rho` absorbs it into the bulk permittivity.
# LOOKS WRONG: the `rho` property says "Conductivity in ohm*m", I would expect "Resistivity", since ohm*m is the unit of resistivity and conductivity is in S/m.
# LOOKS WRONG: the `mu` property says "Complex dielectric permeability", I would expect "Complex magnetic permeability", since permeability is not a dielectric property.
