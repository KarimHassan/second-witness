from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

from skrf.frequency import Frequency
from skrf.media.freespace import Freespace

NPOINTS = 5


def make_frequency():
    return Frequency(1, 10, NPOINTS, unit="ghz")


def make_dc(ep_r, mu_r, freq=None):
    """
    Stand-in exposing the documented inputs: frequency, Z and Y.
    Inverting the documented equations:
      mu_r = -1j*Z/(w*mu_0)      ->  Z = 1j*w*mu_0*mu_r
      ep_r = -1j*Y/(w*epsilon_0) ->  Y = 1j*w*epsilon_0*ep_r
    """
    freq = make_frequency() if freq is None else freq
    w = freq.w
    ones = np.ones(len(w))
    return SimpleNamespace(
        frequency=freq,
        Z=1j * w * mu_0 * mu_r * ones,
        Y=1j * w * epsilon_0 * ep_r * ones,
    )


def assert_relative_material(media, ep_r, mu_r):
    # Dividing by vacuum (ep_r = mu_r = 1) gives the relative values,
    # whether the properties return relative or absolute quantities.
    vacuum = Freespace(frequency=media.frequency)
    n = len(media.frequency.f)
    np.testing.assert_allclose(
        np.broadcast_to(media.ep / vacuum.ep, n),
        np.broadcast_to(ep_r, n),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        np.broadcast_to(media.mu / vacuum.mu, n),
        np.broadcast_to(mu_r, n),
        rtol=1e-10,
    )


def test_returns_freespace():
    media = Freespace.from_distributed_circuit(make_dc(1, 1))
    assert isinstance(media, Freespace)


def test_uses_circuit_frequency():
    dc = make_dc(2, 1)
    media = Freespace.from_distributed_circuit(dc)
    np.testing.assert_allclose(media.frequency.f, dc.frequency.f)


@pytest.mark.parametrize(
    "ep_r, mu_r",
    [
        (1, 1),  # vacuum: -1j*(1j*1) = 1
        (11.9, 1),  # -1j*(1j*11.9) = 11.9
        (1, 3),  # -1j*(1j*3) = 3
        (4 - 0.5j, 1),  # -1j*(1j*(4-0.5j)) = 4-0.5j
        (1, 2 - 0.25j),  # -1j*(1j*(2-0.25j)) = 2-0.25j
        (11.9 - 1.1j, 1.1 - 0.1j),  # same identity for both
    ],
)
def test_recovers_material_parameters(ep_r, mu_r):
    media = Freespace.from_distributed_circuit(make_dc(ep_r, mu_r))
    assert_relative_material(media, ep_r, mu_r)


def test_rlgc_values_give_frequency_dependent_parameters():
    freq = make_frequency()
    w = freq.w
    R, L, G, C = 5.0, 2e-6, 0.02, 30e-12
    dc = SimpleNamespace(frequency=freq, Z=R + 1j * w * L, Y=G + 1j * w * C)
    media = Freespace.from_distributed_circuit(dc)

    # ep_r = -1j*(G + 1j*w*C)/(w*eps0) = C/eps0 - 1j*G/(w*eps0)
    ep_r = C / epsilon_0 - 1j * G / (w * epsilon_0)
    # mu_r = -1j*(R + 1j*w*L)/(w*mu0) = L/mu0 - 1j*R/(w*mu0)
    mu_r = L / mu_0 - 1j * R / (w * mu_0)

    assert_relative_material(media, ep_r, mu_r)


def test_matches_directly_constructed_freespace():
    freq = make_frequency()
    # -1j*(1j*(3-0.3j)) = 3-0.3j and -1j*(1j*(1.5-0.2j)) = 1.5-0.2j
    ep_r, mu_r = 3 - 0.3j, 1.5 - 0.2j
    media = Freespace.from_distributed_circuit(make_dc(ep_r, mu_r, freq))
    direct = Freespace(frequency=freq, ep_r=ep_r, mu_r=mu_r)

    np.testing.assert_allclose(media.gamma, direct.gamma, rtol=1e-10)
    np.testing.assert_allclose(
        media.z0_characteristic, direct.z0_characteristic, rtol=1e-10
    )


def test_lossy_circuit_attenuates_and_propagates_forward():
    # negative imaginary ep_r and mu_r are lossy
    media = Freespace.from_distributed_circuit(make_dc(4 - 0.5j, 2 - 0.1j))
    # Media convention: real(gamma) > 0 attenuates, imag(gamma) > 0 is forward
    assert np.all(np.real(media.gamma) > 0)
    assert np.all(np.imag(media.gamma) > 0)


def test_z0_override_is_passed_to_init():
    media = Freespace.from_distributed_circuit(make_dc(2, 1), z0_override=75)
    # the override replaces the media z0, so every point is 75
    np.testing.assert_allclose(media.z0, 75)


def test_rho_is_passed_to_init():
    media = Freespace.from_distributed_circuit(make_dc(2, 1), rho=1e-3)
    # rho is given as 1e-3 ohm-m and stored unchanged
    np.testing.assert_allclose(media.rho, 1e-3)


# LOOKS WRONG: the `rho` property is documented as "Conductivity in ohm*m", I would expect "Resistivity", because ohm*m is the unit of resistivity and the class parameter `rho` is described as resistivity.
# NOT SETTLED: the docs do not say whether port settings of `dc` (such as z0_port) carry over to the new Freespace or come only from *args/**kwargs; which is intended?
