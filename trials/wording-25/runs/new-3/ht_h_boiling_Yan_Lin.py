import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Definitions used:
#   G     = m / A_channel_flow
#   G_eq  = G * [1 - x + x * sqrt(rhol / rhog)]
#   Re    = G * Dh / mul
#   Re_eq = G_eq * Dh / mul
#   Bo_eq = q / (G_eq * Hvap)
#   Pr_l  = Cpl * mul / kl
#   h     = 1.926 * (kl / Dh) * Re_eq * Pr_l**(1/3) * Bo_eq**0.3 * Re**-0.5

# Chosen so that 1.926*kl/Dh = 48.15 and Pr_l = 5000*1.6e-4/0.1 = 8
BASE = dict(Dh=0.004, rhol=810.0, rhog=10.0, mul=1.6e-4, kl=0.1,
            Hvap=204800.0, Cpl=5000.0, A_channel_flow=0.001)


def h(**changes):
    kwargs = dict(BASE, m=0.064, x=0.5, q=64000.0)
    kwargs.update(changes)
    return h_boiling_Yan_Lin(**kwargs)


def test_saturated_liquid():
    # G = G_eq = 100; Re = Re_eq = 100*0.004/1.6e-4 = 2500
    # Bo = 20000/(100*204800) = 1/1024, so Bo**0.3 = 1/8
    # h = 48.15 * 2500 * 2 * 1/8 / 50 = 601.875
    assert h(m=0.1, x=0.0, q=20000.0) == pytest.approx(601.875, rel=1e-10)


def test_two_phase_midquality():
    # G = 64; factor = 0.5 + 0.5*9 = 5; G_eq = 320
    # Re = 1600; Re_eq = 8000; Bo = 64000/(320*204800) = 1/1024
    # h = 48.15 * 8000 * 2 * 1/8 / 40 = 2407.5
    assert h() == pytest.approx(2407.5, rel=1e-10)


def test_saturated_vapor_quality():
    # G = 32; factor = 9; G_eq = 288; Re = 800; Re_eq = 7200
    # Bo = 57600/(288*204800) = 1/1024
    # h = 48.15 * 7200 * 2 * 1/8 / sqrt(800) = 86670/sqrt(800)
    expected = 86670.0 / np.sqrt(800.0)
    assert h(m=0.032, x=1.0, q=57600.0) == pytest.approx(expected, rel=1e-10)


def test_documented_example():
    # G = 0.1; G_eq = 0.1*(0.6 + 0.4*sqrt(567/18.09)) = 0.2839404
    # Re = 1.282051; Re_eq = 3.64026; Pr = 3.990698; Bo = 0.391319
    # h = 1.926*43 * 3.64026 * 1.586170 * 0.754673 / 1.132277 = 318.72
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0,
                               rhog=18.09, kl=0.086, Cpl=2200.0, mul=156e-6,
                               Hvap=9e5, q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-10)


def test_heat_flux_exponent():
    # q * 1024 gives h * 1024**0.3 = h * 8; 2407.5 * 8 = 19260
    assert h(q=64000.0 * 1024) == pytest.approx(19260.0, rel=1e-10)


def test_heat_of_vaporization_exponent():
    # Hvap * 1024 gives h / 8; 2407.5 / 8 = 300.9375
    assert h(Hvap=204800.0 * 1024) == pytest.approx(300.9375, rel=1e-10)


def test_prandtl_exponent():
    # Cpl * 8 gives Pr * 8 and h * 2; 2407.5 * 2 = 4815
    assert h(Cpl=40000.0) == pytest.approx(4815.0, rel=1e-10)


def test_mass_flow_exponent():
    # h varies as G**(1 - 0.3 - 0.5) = G**0.2; m * 32 gives h * 2 = 4815
    assert h(m=0.064 * 32) == pytest.approx(4815.0, rel=1e-10)


def test_depends_on_mass_flux():
    # m and A_channel_flow both doubled leave G, and so h = 2407.5, unchanged
    result = h(m=0.128, A_channel_flow=0.002)
    assert result == pytest.approx(2407.5, rel=1e-10)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], since it is width times amplitude and m/A_flow must be a mass flux.
# LOOKS WRONG: the example has Re_eq of about 3.6, I would expect a value within the claimed 2000 < Re_eq < 10000, since it lies far outside the correlation's range.
# LOOKS WRONG: Dh is given as 4*lambda/phi while the flow area uses amplitude, I would expect 4*amplitude/phi, since lambda usually denotes corrugation wavelength.

# NOT SETTLED: whether m is the flow through one channel or the whole exchanger; should m be per channel to match the single-channel area 2*width*amplitude?

# WORDING: "in a PHD with 2 channels", and the correction is "in a PHE with 2 channels".
