import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

# Z0 = sqrt(Z'/Y'). For a plane wave, Z' = j*w*mu0*mu_r and Y' = j*w*ep0*ep_r,
# so Z0 = sqrt(mu0/ep0) * sqrt(mu_r/ep_r).
MU0 = 4e-7 * np.pi  # H/m
EP0 = 8.8541878128e-12  # F/m
ETA0 = np.sqrt(MU0 / EP0)  # about 376.730313 ohm
RTOL = 1e-7


def make_freq():
    return Frequency(75, 110, 3, "ghz")


def check(media, expected):
    z0 = media.z0_characteristic
    np.testing.assert_allclose(z0, expected * np.ones(3), rtol=RTOL)


def test_returns_ndarray():
    z0 = Freespace(frequency=make_freq()).z0_characteristic
    assert isinstance(z0, np.ndarray)


def test_vacuum_impedance():
    # sqrt(4*pi*1e-7 / 8.8541878128e-12) = 376.730313 ohm
    check(Freespace(frequency=make_freq()), 376.730313)


@pytest.mark.parametrize(
    "ep_r, mu_r, expected",
    [
        (4, 1, 188.3651567),  # 376.730313 * sqrt(1/4) = 376.730313 / 2
        (1, 4, 753.460626),  # 376.730313 * sqrt(4/1) = 376.730313 * 2
        (9, 4, 251.153542),  # 376.730313 * sqrt(4/9) = 376.730313 * 2/3
        (5, 5, 376.730313),  # 376.730313 * sqrt(5/5)
    ],
)
def test_real_material(ep_r, mu_r, expected):
    check(Freespace(frequency=make_freq(), ep_r=ep_r, mu_r=mu_r), expected)


def test_documented_example_permittivity():
    # eta0 * sqrt(1/11.9)
    check(Freespace(frequency=make_freq(), ep_r=11.9), ETA0 / np.sqrt(11.9))


def test_complex_permittivity():
    # sqrt(3-4j) = 2-1j, so eta0/(2-1j) = eta0*(2+1j)/5 = eta0*(0.4+0.2j)
    check(Freespace(frequency=make_freq(), ep_r=3 - 4j), ETA0 * (0.4 + 0.2j))


def test_complex_permeability():
    # sqrt(3-4j) = 2-1j, so Z0 = eta0*(2-1j)
    check(Freespace(frequency=make_freq(), mu_r=3 - 4j), ETA0 * (2 - 1j))


def test_equal_complex_permittivity_and_permeability():
    # sqrt((3-4j)/(3-4j)) = 1
    check(Freespace(frequency=make_freq(), ep_r=3 - 4j, mu_r=3 - 4j), ETA0)


def test_electric_loss_tangent():
    # ep_r = 3*(1 - j*4/3) = 3-4j, so Z0 = eta0*(0.4+0.2j)
    media = Freespace(frequency=make_freq(), ep_r=3, ep_loss_tan=4 / 3)
    check(media, ETA0 * (0.4 + 0.2j))


def test_electric_loss_tangent_ignores_imaginary_part():
    # imag(-100j) is ignored: ep_r = 3*(1 - j*4/3) = 3-4j
    media = Freespace(frequency=make_freq(), ep_r=3 - 100j, ep_loss_tan=4 / 3)
    check(media, ETA0 * (0.4 + 0.2j))


def test_magnetic_loss_tangent():
    # mu_r = 3*(1 - j*4/3) = 3-4j, so Z0 = eta0*(2-1j)
    media = Freespace(frequency=make_freq(), mu_r=3, mu_loss_tan=4 / 3)
    check(media, ETA0 * (2 - 1j))


def test_magnetic_loss_tangent_ignores_imaginary_part():
    # imag(-100j) is ignored: mu_r = 3-4j, so Z0 = eta0*(2-1j)
    media = Freespace(frequency=make_freq(), mu_r=3 - 100j, mu_loss_tan=4 / 3)
    check(media, ETA0 * (2 - 1j))


def test_array_permittivity():
    # eta0/sqrt([1, 4, 16]) = eta0*[1, 1/2, 1/4]
    media = Freespace(frequency=make_freq(), ep_r=np.array([1, 4, 16]))
    np.testing.assert_allclose(
        media.z0_characteristic, ETA0 * np.array([1, 0.5, 0.25]), rtol=RTOL
    )


def test_array_permeability():
    # eta0*sqrt([1, 4, 16]) = eta0*[1, 2, 4]
    media = Freespace(frequency=make_freq(), mu_r=np.array([1, 4, 16]))
    np.testing.assert_allclose(
        media.z0_characteristic, ETA0 * np.array([1, 2, 4]), rtol=RTOL
    )


def test_port_impedance_does_not_change_characteristic_impedance():
    # z0_port only renormalizes networks: Z0 = eta0/sqrt(4) = 188.3651567
    media = Freespace(frequency=make_freq(), ep_r=4, z0_port=50)
    check(media, 188.3651567)


# LOOKS WRONG: the `rho` property says "Conductivity in ohm*m", I would expect "Resistivity in ohm*m", because ohm*m is the unit of resistivity and the class parameter calls it that.
# LOOKS WRONG: `rho` is described as the resistivity "of the conductor walls", I would expect the resistivity of the medium, because a plane wave in free space has no walls and `ep_with_rho` absorbs it into the permittivity.
# NOT SETTLED: whether `z0_characteristic` includes `rho` through `ep_with_rho` is not stated; should a finite resistivity change the returned impedance?
# NOT SETTLED: whether `z0_characteristic` returns `z0_override` or the material's own impedance when an override is given is not stated; which should it return?
