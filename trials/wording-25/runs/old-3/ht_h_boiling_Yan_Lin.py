import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


# Base case chosen so the intermediate groups are round numbers:
#   G = m/A = 0.03/3e-4 = 100 kg/m^2/s
#   Re = G*Dh/mul = 100*0.004/2e-4 = 2000
#   Pr = Cpl*mul/kl = 4000*2e-4/0.1 = 8, so Pr^(1/3) = 2
#   sqrt(rhol/rhog) = sqrt(1000/40) = 5
#   kl/Dh = 0.1/0.004 = 25
BASE = dict(m=0.03, x=0.5, Dh=0.004, rhol=1000.0, rhog=40.0, mul=2e-4,
            kl=0.1, Hvap=2e5, Cpl=4000.0, q=15000.0, A_channel_flow=3e-4)


def call(**changes):
    return h_boiling_Yan_Lin(**{**BASE, **changes})


def test_base_case():
    # G_eq = 100*(0.5 + 0.5*5) = 300
    # Re_eq = 300*0.004/2e-4 = 6000
    # Bo_eq = 15000/(300*2e5) = 2.5e-4
    # h = 1.926*25*6000*2*(2.5e-4)^0.3*2000^-0.5
    expected = 1.926 * 25 * 6000 * 2 * 2.5e-4**0.3 / np.sqrt(2000)
    assert call() == pytest.approx(expected, rel=1e-10)


def test_zero_quality_equivalent_flux_equals_total_flux():
    # G_eq = 100*(1 - 0 + 0) = 100; Re_eq = Re = 2000
    # Bo_eq = 15000/(100*2e5) = 7.5e-4
    # h = 1.926*25*2000*2*(7.5e-4)^0.3*2000^-0.5
    expected = 1.926 * 25 * 2000 * 2 * 7.5e-4**0.3 / np.sqrt(2000)
    assert call(x=0.0) == pytest.approx(expected, rel=1e-10)


def test_full_quality():
    # G_eq = 100*(0 + 1*5) = 500; Re_eq = 500*0.004/2e-4 = 10000
    # Bo_eq = 15000/(500*2e5) = 1.5e-4
    # h = 1.926*25*10000*2*(1.5e-4)^0.3*2000^-0.5
    expected = 1.926 * 25 * 10000 * 2 * 1.5e-4**0.3 / np.sqrt(2000)
    assert call(x=1.0) == pytest.approx(expected, rel=1e-10)


def test_documented_example():
    # G = 3e-5/3e-4 = 0.1; G_eq = 0.1*(0.6 + 0.4*5.598507) = 0.2839403
    # Re_eq = 3.640260; Re = 1.282051; Pr^(1/3) = 1.586152
    # Bo_eq = 1e5/(0.2839403*9e5) = 0.391319; Bo_eq^0.3 = 0.754674
    # h = 1.926*43*3.640260*1.586152*0.754674/sqrt(1.282051) = 318.72
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0,
                               rhog=18.09, kl=0.086, Cpl=2200.0, mul=156e-6,
                               Hvap=9e5, q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.72, rel=1e-4)
    assert result == pytest.approx(318.7228565961241, rel=1e-10)


@pytest.mark.parametrize("name, factor, exponent", [
    ("q", 2.0, 0.3),           # Bo_eq^0.3
    ("Hvap", 2.0, -0.3),       # Bo_eq^0.3
    ("Cpl", 8.0, 1.0/3.0),     # Pr^(1/3)
    ("kl", 8.0, 2.0/3.0),      # kl^1 * kl^(-1/3)
    ("Dh", 4.0, -0.5),         # Dh^-1 * Re_eq^1 * Re^-0.5
    ("m", 32.0, 0.2),          # G^1 * G^-0.3 * G^-0.5
    ("A_channel_flow", 32.0, -0.2),  # G is proportional to 1/A
    ("mul", 64.0, -1.0/6.0),   # mul^-1 * mul^0.5 * mul^(1/3)
])
def test_power_law_dependence(name, factor, exponent):
    # h(factor*v)/h(v) = factor^exponent, from the exponents noted above
    ratio = call(**{name: BASE[name] * factor}) / call()
    assert ratio == pytest.approx(factor**exponent, rel=1e-10)


def test_only_density_ratio_matters():
    # rhol/rhog is unchanged when both densities are multiplied by 3
    assert call(rhol=3000.0, rhog=120.0) == pytest.approx(call(), rel=1e-10)


def test_only_mass_flux_matters():
    # G = m/A is unchanged when both are multiplied by 7
    result = call(m=0.21, A_channel_flow=2.1e-3)
    assert result == pytest.approx(call(), rel=1e-10)


def test_quality_dependence():
    # Only G_eq depends on x: h ~ G_eq^1 * G_eq^-0.3 = G_eq^0.7
    # G_eq(0.8)/G_eq(0.2) = (0.2 + 0.8*5)/(0.8 + 0.2*5) = 4.2/1.8
    ratio = call(x=0.8) / call(x=0.2)
    assert ratio == pytest.approx((4.2 / 1.8)**0.7, rel=1e-10)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is width times amplitude and m/A must be a mass flux.
# LOOKS WRONG: the example gives Re_eq of about 3.6 and Bo_eq of about 0.39, I would expect inputs within 2000 < Re_eq < 10000 with a far smaller Bo_eq, because it is far outside the stated validity.
# LOOKS WRONG: Dh is given as 4*lambda/phi, I would expect the corrugation amplitude in place of lambda (or lambda defined as such), because lambda usually denotes wavelength while A_ch uses amplitude.

# NOT SETTLED: whether m is the flow through one channel or the whole exchanger; is A_channel_flow (2*width*amplitude, apparently one channel) meant to be paired with a per-channel m?
