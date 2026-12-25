import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

# Vacuum permeability in H/m. The CODATA value differs by less than 1e-9 relative.
MU_0 = 4e-7 * np.pi
NPOINTS = 5


def make_freq():
    return Frequency(75, 110, NPOINTS, unit="ghz")


def assert_mu(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=complex)
    # A scalar result and a constant per-frequency array are both accepted.
    expected = np.broadcast_to(expected, np.broadcast_shapes(actual.shape, expected.shape))
    actual = np.broadcast_to(actual, expected.shape)
    # atol=0 because the values are of order 1e-6.
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


def test_default_is_vacuum_permeability():
    media = Freespace(frequency=make_freq())
    # mu_0 * (1 + 0j) = 4*pi*1e-7
    assert_mu(media.mu, MU_0)


@pytest.mark.parametrize("mu_r", [1, 2.5, 100.0])
def test_real_mu_r_scales_mu_0(mu_r):
    media = Freespace(frequency=make_freq(), mu_r=mu_r)
    # mu_0 * mu_r
    assert_mu(media.mu, MU_0 * mu_r)


def test_complex_lossy_mu_r():
    media = Freespace(frequency=make_freq(), mu_r=1.1 - 0.1j)
    # mu_0 * (1.1 - 0.1j) = mu_0*1.1 - 1j*mu_0*0.1
    assert_mu(media.mu, MU_0 * 1.1 - 1j * MU_0 * 0.1)


def test_positive_imaginary_part_keeps_its_sign():
    media = Freespace(frequency=make_freq(), mu_r=2 + 0.5j)
    # mu_0 * (2 + 0.5j)
    assert_mu(media.mu, MU_0 * (2 + 0.5j))


def test_loss_tangent_with_real_mu_r():
    media = Freespace(frequency=make_freq(), mu_r=3.0, mu_loss_tan=0.2)
    # mu_0 * 3 * (1 - 0.2j) = mu_0 * (3 - 0.6j)
    assert_mu(media.mu, MU_0 * (3 - 0.6j))


@pytest.mark.parametrize("imag", [-0.7, 0.0, 0.9])
def test_loss_tangent_ignores_imaginary_part_of_mu_r(imag):
    media = Freespace(frequency=make_freq(), mu_r=2 + 1j * imag, mu_loss_tan=0.1)
    # mu_0 * Re[mu_r] * (1 - 0.1j) = mu_0 * (2 - 0.2j)
    assert_mu(media.mu, MU_0 * (2 - 0.2j))


def test_zero_loss_tangent_still_discards_imaginary_part():
    media = Freespace(frequency=make_freq(), mu_r=4 - 2j, mu_loss_tan=0.0)
    # mu_0 * 4 * (1 - 0j) = 4*mu_0
    assert_mu(media.mu, 4 * MU_0)


def test_array_mu_r():
    mu_r = np.array([1, 2 - 0.1j, 3 - 0.2j, 4 - 0.3j, 5 - 0.4j])
    media = Freespace(frequency=make_freq(), mu_r=mu_r)
    # element-wise mu_0 * mu_r
    expected = MU_0 * np.array([1, 2 - 0.1j, 3 - 0.2j, 4 - 0.3j, 5 - 0.4j])
    assert np.shape(media.mu) == (NPOINTS,)
    assert_mu(media.mu, expected)


def test_array_mu_r_with_scalar_loss_tangent():
    mu_r = np.array([1 - 5j, 2, 3 + 1j, 4, 5 - 1j])
    media = Freespace(frequency=make_freq(), mu_r=mu_r, mu_loss_tan=0.5)
    # Re[mu_r] = 1..5, each times (1 - 0.5j)
    expected = MU_0 * np.array([1 - 0.5j, 2 - 1j, 3 - 1.5j, 4 - 2j, 5 - 2.5j])
    assert_mu(media.mu, expected)


def test_array_loss_tangent_with_scalar_mu_r():
    tan_d = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    media = Freespace(frequency=make_freq(), mu_r=2.0, mu_loss_tan=tan_d)
    # 2 * (1 - j*tan_d)
    expected = MU_0 * np.array([2, 2 - 0.2j, 2 - 0.4j, 2 - 0.6j, 2 - 0.8j])
    assert_mu(media.mu, expected)


def test_permittivity_and_resistivity_do_not_affect_mu():
    media = Freespace(
        frequency=make_freq(),
        ep_r=11.9 - 1.1j,
        ep_loss_tan=0.3,
        mu_r=1.5 - 0.25j,
        rho=1e-3,
    )
    # mu_0 * (1.5 - 0.25j)
    assert_mu(media.mu, MU_0 * (1.5 - 0.25j))


def test_z0_arguments_do_not_affect_mu():
    media = Freespace(frequency=make_freq(), mu_r=2.0, z0_port=50, z0_override=75)
    # mu_0 * 2
    assert_mu(media.mu, 2 * MU_0)


# LOOKS WRONG: `mu` is described as "Complex dielectric permeability", I would expect "Complex magnetic permeability", since dielectric refers to permittivity.
# LOOKS WRONG: the `rho` property says "Conductivity in ohm*m", I would expect "Resistivity", since ohm*m is the unit of resistivity and the class documentation calls it that.
# NOT SETTLED: the shape of `mu` for scalar inputs is unstated; should it be a scalar or an array with one value per frequency point?
