import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

# Vacuum permittivity in F/m (CODATA 2018). rtol=1e-8 also admits CODATA 2022.
EP0 = 8.8541878128e-12
RTOL = 1e-8
NPOINTS = 3


def make_freq():
    return Frequency(75, 110, NPOINTS, "GHz")


def check(actual, expected):
    # A scalar or a per-frequency array is accepted for constant inputs.
    actual = np.asarray(actual)
    assert actual.shape in [(), (NPOINTS,)]
    # atol stays 0 because the values are of order 1e-11.
    assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=RTOL, atol=0)


def test_default_is_vacuum_permittivity():
    media = Freespace(frequency=make_freq())
    # ep = EP0 * (1 + 0j) = 8.8541878128e-12
    check(media.ep, 8.8541878128e-12 + 0j)


def test_real_relative_permittivity():
    media = Freespace(frequency=make_freq(), ep_r=11.9)
    # 8.8541878128e-12 * 11.9 = 105.36483497232e-12
    check(media.ep, 105.36483497232e-12 + 0j)


def test_complex_relative_permittivity_keeps_imaginary_part():
    media = Freespace(frequency=make_freq(), ep_r=11.9 - 1.1j)
    # real: 8.8541878128e-12 * 11.9 = 105.36483497232e-12
    # imag: 8.8541878128e-12 * -1.1 = -9.73960659408e-12
    check(media.ep, 105.36483497232e-12 - 9.73960659408e-12j)


def test_electric_loss_tangent():
    media = Freespace(frequency=make_freq(), ep_r=11.9, ep_loss_tan=0.1)
    # real: EP0 * 11.9 = 105.36483497232e-12
    # imag: -105.36483497232e-12 * 0.1 = -10.536483497232e-12
    check(media.ep, 105.36483497232e-12 - 10.536483497232e-12j)


def test_loss_tangent_overrides_imaginary_part_of_ep_r():
    media = Freespace(frequency=make_freq(), ep_r=4 - 3j, ep_loss_tan=0.25)
    # real: EP0 * 4 = 35.4167512512e-12
    # imag: -35.4167512512e-12 * 0.25 = -8.8541878128e-12
    check(media.ep, 35.4167512512e-12 - 8.8541878128e-12j)


def test_zero_loss_tangent_discards_imaginary_part_of_ep_r():
    media = Freespace(frequency=make_freq(), ep_r=2 - 1j, ep_loss_tan=0)
    # EP0 * Re[2 - 1j] * (1 - 0j) = 17.7083756256e-12
    check(media.ep, 17.7083756256e-12 + 0j)


def test_array_relative_permittivity():
    ep_r = np.array([1 - 0.5j, 2 - 1j, 4 - 2j])
    media = Freespace(frequency=make_freq(), ep_r=ep_r)
    # EP0 * (1 - 0.5j) =  8.8541878128e-12 -  4.4270939064e-12j
    # EP0 * (2 - 1j)   = 17.7083756256e-12 -  8.8541878128e-12j
    # EP0 * (4 - 2j)   = 35.4167512512e-12 - 17.7083756256e-12j
    expected = np.array([
        8.8541878128e-12 - 4.4270939064e-12j,
        17.7083756256e-12 - 8.8541878128e-12j,
        35.4167512512e-12 - 17.7083756256e-12j,
    ])
    assert_allclose(media.ep, expected, rtol=RTOL, atol=0)


def test_array_loss_tangent():
    loss_tan = np.array([0.1, 0.2, 0.5])
    media = Freespace(frequency=make_freq(), ep_r=2, ep_loss_tan=loss_tan)
    # real: EP0 * 2 = 17.7083756256e-12
    # imag: -17.7083756256e-12 * [0.1, 0.2, 0.5]
    #     = [-1.77083756256, -3.54167512512, -8.8541878128] * 1e-12
    expected = np.array([
        17.7083756256e-12 - 1.77083756256e-12j,
        17.7083756256e-12 - 3.54167512512e-12j,
        17.7083756256e-12 - 8.8541878128e-12j,
    ])
    assert_allclose(media.ep, expected, rtol=RTOL, atol=0)


def test_array_ep_r_with_scalar_loss_tangent():
    ep_r = np.array([1 - 9j, 2 - 9j, 4 - 9j])
    media = Freespace(frequency=make_freq(), ep_r=ep_r, ep_loss_tan=0.5)
    # EP0 * Re[ep_r] * (1 - 0.5j), with Re[ep_r] = [1, 2, 4]
    expected = np.array([
        8.8541878128e-12 - 4.4270939064e-12j,
        17.7083756256e-12 - 8.8541878128e-12j,
        35.4167512512e-12 - 17.7083756256e-12j,
    ])
    assert_allclose(media.ep, expected, rtol=RTOL, atol=0)


@pytest.mark.parametrize("kwargs", [
    {"mu_r": 3 - 2j},
    {"mu_r": 3, "mu_loss_tan": 0.4},
    {"rho": 1e-3},
])
def test_ep_ignores_permeability_and_resistivity(kwargs):
    media = Freespace(frequency=make_freq(), ep_r=2 - 1j, **kwargs)
    # The ep formula has no mu or rho term: EP0 * (2 - 1j)
    check(media.ep, 17.7083756256e-12 - 8.8541878128e-12j)


# LOOKS WRONG: the rho property says "Conductivity in ohm*m", I would expect "Resistivity", because ohm*m is the unit of resistivity and the class parameter calls rho resistivity.
# LOOKS WRONG: plot_ep_mu is documented as plotting "complex permittivity with resistivity", I would expect permittivity and permeability, because of its name and because resistivity belongs to ep_with_rho.
