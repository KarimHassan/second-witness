import numpy as np
import pytest
from scipy.constants import epsilon_0

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

# The documented formula is eps - j/(rho*omega), with omega = 2*pi*f and f in Hz.
# 1/(rho*omega) has units of F/m, so eps must be the absolute permittivity,
# eps = epsilon_0 * ep_r, with epsilon_0 = 8.8541878e-12 F/m.

NPOINTS = 3


def make_frequency():
    # 1, 2, 3 GHz
    return Frequency(1, 3, NPOINTS, unit="ghz")


def omega():
    # 2*pi*[1e9, 2e9, 3e9] rad/s
    return 2 * np.pi * np.array([1e9, 2e9, 3e9])


def check(result, expected):
    result = np.broadcast_to(np.asarray(result, dtype=complex), (NPOINTS,))
    expected = np.broadcast_to(np.asarray(expected, dtype=complex), (NPOINTS,))
    # Real and imaginary parts are checked separately so that a small part
    # cannot be hidden by a large one.
    np.testing.assert_allclose(result.real, expected.real, rtol=1e-7, atol=1e-25)
    np.testing.assert_allclose(result.imag, expected.imag, rtol=1e-7, atol=1e-25)


def test_vacuum_without_resistivity():
    media = Freespace(frequency=make_frequency())
    # eps = 8.8541878e-12 * 1, with no resistive term
    check(media.ep_with_rho, epsilon_0)


def test_complex_ep_r_without_resistivity():
    media = Freespace(frequency=make_frequency(), ep_r=11.9 - 1.1j)
    # eps = 8.8541878e-12 * (11.9 - 1.1j)
    check(media.ep_with_rho, epsilon_0 * (11.9 - 1.1j))


def test_vacuum_with_unit_resistivity():
    media = Freespace(frequency=make_frequency(), rho=1.0)
    # real: 8.8541878e-12
    # imag: -1/(1 * 2*pi*f) = [-1.5915494e-10, -7.9577472e-11, -5.3051648e-11]
    expected = epsilon_0 - 1j / (1.0 * omega())
    check(media.ep_with_rho, expected)


def test_imaginary_part_at_1ghz_numeric_value():
    media = Freespace(frequency=make_frequency(), rho=100.0)
    result = np.asarray(media.ep_with_rho)
    # -1/(100 * 2*pi*1e9) = -1/6.2831853e11 = -1.5915494e-12
    assert result[0].imag == pytest.approx(-1.5915494e-12, rel=1e-6, abs=0)
    # 8.8541878e-12 * 1
    assert result[0].real == pytest.approx(8.8541878e-12, rel=1e-6, abs=0)


def test_complex_ep_r_adds_dielectric_and_resistive_loss():
    media = Freespace(frequency=make_frequency(), ep_r=4 - 0.5j, rho=10.0)
    # real: 4 * eps0
    # imag: -0.5 * eps0 - 1/(10 * 2*pi*f)
    expected = 4 * epsilon_0 - 1j * (0.5 * epsilon_0 + 1 / (10.0 * omega()))
    check(media.ep_with_rho, expected)


def test_loss_tangent_with_resistivity():
    media = Freespace(frequency=make_frequency(), ep_r=2.0, ep_loss_tan=0.1, rho=50.0)
    # real: 2 * eps0
    # imag: -2 * 0.1 * eps0 - 1/(50 * 2*pi*f)
    expected = 2 * epsilon_0 - 1j * (0.2 * epsilon_0 + 1 / (50.0 * omega()))
    check(media.ep_with_rho, expected)


def test_loss_tangent_overrides_imaginary_part_of_ep_r():
    media = Freespace(frequency=make_frequency(), ep_r=2.0 - 7j, ep_loss_tan=0.1, rho=50.0)
    # imag(ep_r) = -7 is ignored:
    # eps0 * 2 * (1 - 0.1j) - j/(50 * 2*pi*f)
    expected = epsilon_0 * (2 - 0.2j) - 1j / (50.0 * omega())
    check(media.ep_with_rho, expected)


def test_frequency_dependent_resistivity():
    rho = np.array([1.0, 2.0, 4.0])
    media = Freespace(frequency=make_frequency(), ep_r=3.0, rho=rho)
    # rho*omega = 2*pi*[1*1e9, 2*2e9, 4*3e9] = 2*pi*[1e9, 4e9, 12e9]
    expected = 3 * epsilon_0 - 1j / (2 * np.pi * np.array([1e9, 4e9, 12e9]))
    check(media.ep_with_rho, expected)


def test_frequency_dependent_ep_r():
    ep_r = np.array([2 - 0.1j, 3 - 0.2j, 4 - 0.3j])
    media = Freespace(frequency=make_frequency(), ep_r=ep_r, rho=5.0)
    # eps0 * [2-0.1j, 3-0.2j, 4-0.3j] - j/(5 * 2*pi*f)
    expected = epsilon_0 * ep_r - 1j / (5.0 * omega())
    check(media.ep_with_rho, expected)


def test_very_high_resistivity_approaches_ep():
    media = Freespace(frequency=make_frequency(), ep_r=2.0, rho=1e20)
    # 1/(1e20 * 6.28e9) = 1.6e-30, negligible against 2*eps0 = 1.77e-11
    result = np.broadcast_to(media.ep_with_rho, (NPOINTS,))
    np.testing.assert_allclose(result, 2 * epsilon_0, rtol=1e-12)


def test_resistive_term_does_not_alter_ep():
    media = Freespace(frequency=make_frequency(), ep_r=2.0, rho=1.0)
    media.ep_with_rho
    # ep remains 2 * eps0, without the resistive term
    check(media.ep, 2 * epsilon_0)


def test_permeability_does_not_affect_result():
    media = Freespace(frequency=make_frequency(), ep_r=2.0, mu_r=5 - 1j, rho=1.0)
    # mu does not appear in eps - j/(rho*omega)
    expected = 2 * epsilon_0 - 1j / (1.0 * omega())
    check(media.ep_with_rho, expected)


# LOOKS WRONG: the `rho` property says "Conductivity in ohm*m", I would expect "Resistivity in ohm*m", because ohm*m is the unit of resistivity and the formula divides by rho.
# LOOKS WRONG: `rho` is described as the resistivity "of the conductor walls", I would expect the bulk resistivity of the medium, because free space has no walls and `ep_with_rho` absorbs rho into the permittivity.
# LOOKS WRONG: the `mu` property says "Complex dielectric permeability", I would expect "Complex magnetic permeability", because permeability is a magnetic property.
# LOOKS WRONG: `plot_ep_mu` says it plots "permittivity with resistivity", I would expect permittivity and permeability, because of its name.
