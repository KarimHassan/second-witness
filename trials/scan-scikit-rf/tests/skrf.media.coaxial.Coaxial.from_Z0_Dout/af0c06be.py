import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

C0 = 299792458.0  # m/s, exact SI value
ETA0 = 376.730313668  # ohm, impedance of free space (mu0 * c)

# Conductors good enough that the line is effectively lossless, so the nominal
# (lossless) impedance and the media impedance coincide.
# R/(omega*L) is of order 1e-7 at 1 GHz.
NEARLY_PEC = 1e12


def make_freq():
    return Frequency(1, 10, 3, unit="GHz")


def expected_dint(z0, er, dout):
    # Lossless coax: z0 = ETA0 / (2*pi*sqrt(er)) * ln(Dout/Dint)
    # => Dint = Dout * exp(-2*pi*z0*sqrt(er)/ETA0)
    return dout * np.exp(-2 * np.pi * z0 * np.sqrt(er) / ETA0)


def test_returns_coaxial_instance():
    m = Coaxial.from_Z0_Dout(make_freq(), z0=50, Dout=5e-3)
    assert isinstance(m, Coaxial)


@pytest.mark.parametrize(
    "z0, er, dout",
    [
        # Dint = 5e-3*exp(-0.833910) = 5e-3*0.43435 = 2.1717e-3 m
        (50, 1.0, 5e-3),
        # Dint = 7e-3*exp(-1.250865) = 7e-3*0.28626 = 2.0038e-3 m
        (75, 1.0, 7e-3),
        # Dint = 2.95e-3*exp(-0.833910*1.516575) = 2.95e-3*0.28222 = 0.8325e-3 m
        (50, 2.3, 2.95e-3),
        # Dint = 10e-3*exp(-0.417 * 1.449138) = 10e-3*0.5465 = 5.465e-3 m
        (25, 2.1, 10e-3),
    ],
)
def test_radii_follow_from_impedance_and_outer_diameter(z0, er, dout):
    m = Coaxial.from_Z0_Dout(
        make_freq(), z0=z0, epsilon_r=er, Dout=dout, sigma=NEARLY_PEC
    )
    # b = Dout/2
    np.testing.assert_allclose(m.b, dout / 2, rtol=1e-12)
    # a = Dint/2, with Dint from the lossless relation above
    np.testing.assert_allclose(m.a, expected_dint(z0, er, dout) / 2, rtol=1e-5)


@pytest.mark.parametrize("z0, er", [(30, 1.0), (50, 2.3), (75, 1.5), (120, 1.0)])
def test_media_impedance_is_the_requested_one(z0, er):
    m = Coaxial.from_Z0_Dout(
        make_freq(), z0=z0, epsilon_r=er, Dout=5e-3, sigma=NEARLY_PEC
    )
    # desired characteristic impedance: z0 at every one of the 3 frequencies
    np.testing.assert_allclose(m.z0, np.full(3, z0, dtype=complex), rtol=1e-5)


def test_distributed_l_c_g_of_lossless_line():
    m = Coaxial.from_Z0_Dout(
        make_freq(), z0=50, epsilon_r=2.25, Dout=5e-3, sigma=NEARLY_PEC
    )
    # C = sqrt(er)/(c*z0) = 1.5/(299792458*50) = 1.0007e-10 F/m
    np.testing.assert_allclose(m.C, 1.5 / (C0 * 50), rtol=1e-5)
    # L = z0*sqrt(er)/c = 50*1.5/299792458 = 2.5017e-7 H/m
    np.testing.assert_allclose(m.L, 50 * 1.5 / C0, rtol=1e-5)
    # tan_delta defaults to 0, so G = 0
    np.testing.assert_allclose(m.G, 0, atol=1e-12)


def test_defaults_are_50_ohm_air_line_with_5mm_outer_diameter():
    m = Coaxial.from_Z0_Dout(make_freq(), sigma=NEARLY_PEC)
    # Dout = 0.005 => b = 0.0025 m
    np.testing.assert_allclose(m.b, 2.5e-3, rtol=1e-12)
    # z0 = 50, er = 1 => a = 2.5e-3*exp(-0.833910) = 1.0859e-3 m
    np.testing.assert_allclose(m.a, expected_dint(50, 1, 5e-3) / 2, rtol=1e-5)
    np.testing.assert_allclose(m.z0.real, 50, rtol=1e-5)


def test_default_copper_line_is_close_to_requested_impedance():
    m = Coaxial.from_Z0_Dout(make_freq(), z0=50, Dout=5e-3)
    # copper at 1-10 GHz only perturbs the 50 ohm by a few tenths of a percent
    np.testing.assert_allclose(np.abs(m.z0), 50, rtol=1e-2)


def test_default_frequency_band():
    m = Coaxial.from_Z0_Dout(z0=50)
    # documented Media default: 1-10 GHz with 101 points
    assert m.frequency.npoints == 101
    np.testing.assert_allclose(m.frequency.f[[0, -1]], [1e9, 10e9])


def test_given_frequency_is_used():
    m = Coaxial.from_Z0_Dout(make_freq(), z0=50)
    # 1 to 10 GHz, 3 linear points => 1, 5.5, 10 GHz
    np.testing.assert_allclose(m.frequency.f, [1e9, 5.5e9, 10e9])


def test_z0_port_sets_network_port_impedance():
    m = Coaxial.from_Z0_Dout(make_freq(), z0_port=50, z0=75, sigma=NEARLY_PEC)
    ntwk = m.line(0.1, "m")
    # ports renormalised to z0_port = 50, while the media itself stays 75 ohm
    np.testing.assert_allclose(ntwk.z0, 50)
    np.testing.assert_allclose(m.z0.real, 75, rtol=1e-5)


def test_without_z0_port_networks_use_media_impedance():
    m = Coaxial.from_Z0_Dout(make_freq(), z0=75, sigma=NEARLY_PEC)
    ntwk = m.line(0.1, "m")
    # z0_port None => raw media impedance, 75 ohm
    np.testing.assert_allclose(ntwk.z0.real, 75, rtol=1e-5)
    # matched line: no reflection
    np.testing.assert_allclose(np.abs(ntwk.s[:, 0, 0]), 0, atol=1e-6)


def test_extra_keywords_reach_the_constructor():
    m = Coaxial.from_Z0_Dout(
        make_freq(), z0=50, Dout=5e-3, tan_delta=1e-3, sigma=NEARLY_PEC
    )
    # ep = er*(1 - j*tan_delta) => G/(omega*C) = tan_delta = 1e-3
    omega = 2 * np.pi * np.array([1e9, 5.5e9, 10e9])
    np.testing.assert_allclose(m.G / (omega * m.C), 1e-3, rtol=1e-4)


def test_vector_permittivity():
    er = np.array([1.0, 2.0, 4.0])
    m = Coaxial.from_Z0_Dout(
        make_freq(), z0=50, epsilon_r=er, Dout=5e-3, sigma=NEARLY_PEC
    )
    # a = 2.5e-3*exp(-0.833910*[1, 1.41421, 2])
    #   = [1.0859, 0.7690, 0.4716]e-3 m
    np.testing.assert_allclose(m.a, expected_dint(50, er, 5e-3) / 2, rtol=1e-5)
    np.testing.assert_allclose(m.z0.real, 50, rtol=1e-5)


# NOT SETTLED: whether the "desired characteristic impedance" is the nominal lossless value or the actual z0 including finite-conductivity (and coating or roughness) effects. Should m.z0 equal it exactly for lossy conductors, and if so at which frequency?
# NOT SETTLED: a `dielectric` dict passed through **kw can carry its own ep_r and mu_r, which may conflict with `epsilon_r`. Should the inner diameter be computed from the dict or from `epsilon_r`?
