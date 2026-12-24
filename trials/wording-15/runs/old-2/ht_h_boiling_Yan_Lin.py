import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


# Hand-computed base case, chosen so that Re_eq lies inside 2000-10000.
# G = m/A = 0.03/0.0005 = 60; sqrt(rhol/rhog) = sqrt(1200/75) = 4
# Geq = 60*(1 - 0.5 + 0.5*4) = 150
# Re_eq = 150*0.004/2e-4 = 3000; Re = 60*0.004/2e-4 = 1200
# Pr = 1600*2e-4/0.08 = 4; Bo_eq = 15000/(150*2e5) = 5e-4
BASE = dict(m=0.03, x=0.5, Dh=0.004, rhol=1200.0, rhog=75.0, mul=2e-4,
            kl=0.08, Hvap=2e5, Cpl=1600.0, q=15000.0, A_channel_flow=0.0005)


def reference(m, x, Dh, rhol, rhog, mul, kl, Hvap, Cpl, q, A_channel_flow):
    G = m / A_channel_flow
    Geq = G * (1.0 - x + x * np.sqrt(rhol / rhog))
    Re_eq = Geq * Dh / mul
    Re = G * Dh / mul
    Bo_eq = q / (Geq * Hvap)
    Pr = Cpl * mul / kl
    return 1.926 * (kl / Dh) * Re_eq * np.cbrt(Pr) * Bo_eq**0.3 * Re**-0.5


def test_hand_computed_base_case():
    # h = 1.926*(0.08/0.004)*3000 * 4^(1/3) * (5e-4)^0.3 / sqrt(1200)
    #   = 115560 * 1.5874011 * 0.1022565 / 34.641016 = 541.4952
    assert h_boiling_Yan_Lin(**BASE) == pytest.approx(541.4952, rel=1e-5)


def test_all_liquid_quality():
    # x = 0: Geq = G, so h scales from the base case by (1/2.5)^0.7
    # (Re_eq gives power 1, Bo_eq^0.3 gives power -0.3)
    # h = 541.4952 / 2.5^0.7 = 541.4952 / 1.899144 = 285.1258
    kwargs = dict(BASE, x=0.0)
    assert h_boiling_Yan_Lin(**kwargs) == pytest.approx(285.1258, rel=1e-5)


def test_all_vapor_quality():
    # x = 1: Geq = 4*G, so h = 285.1258 * 4^0.7 = 285.1258 * 2.639016 = 752.4516
    kwargs = dict(BASE, x=1.0)
    assert h_boiling_Yan_Lin(**kwargs) == pytest.approx(752.4516, rel=1e-5)


def test_documented_example():
    # G = 3e-5/3e-4 = 0.1; Geq = 0.1*(0.6 + 0.4*5.59851) = 0.283940
    # Re_eq = 3.64026; Re = 1.282051; Pr = 3.990698; Bo_eq = 0.391317
    # h = 1.926*43*3.64026 * 1.586170 * 0.754672 * 0.883176 = 318.72
    result = h_boiling_Yan_Lin(m=3E-5, x=.4, Dh=0.002, rhol=567., rhog=18.09,
                               kl=0.086, Cpl=2200, mul=156E-6, Hvap=9E5,
                               q=1E5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-9)


@pytest.mark.parametrize("x", [0.1, 0.3, 0.55, 0.8])
@pytest.mark.parametrize("m", [0.0275, 0.035])
@pytest.mark.parametrize("q", [11000.0, 15000.0])
def test_matches_documented_equation(x, m, q):
    # Direct evaluation of the documented equations in reference()
    kwargs = dict(BASE, x=x, m=m, q=q)
    assert h_boiling_Yan_Lin(**kwargs) == pytest.approx(reference(**kwargs), rel=1e-10)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),             # Bo_eq^0.3
    ("m", 0.2),             # G^(1 - 0.3 - 0.5)
    ("Dh", -0.5),           # Dh^(-1 + 1 - 0.5)
    ("Hvap", -0.3),         # Bo_eq^0.3
    ("Cpl", 1.0 / 3.0),     # Pr^(1/3)
    ("kl", 2.0 / 3.0),      # kl^(1 - 1/3)
    ("mul", -1.0 / 6.0),    # mul^(-1 + 1/3 + 0.5)
    ("A_channel_flow", -0.2),  # inverse of the m dependence
])
def test_power_law_dependence(name, exponent):
    # Doubling one input multiplies h by 2^exponent
    doubled = dict(BASE)
    doubled[name] = 2.0 * BASE[name]
    ratio = h_boiling_Yan_Lin(**doubled) / h_boiling_Yan_Lin(**BASE)
    assert ratio == pytest.approx(2.0**exponent, rel=1e-10)


def test_equal_densities_make_quality_irrelevant():
    # rhol = rhog gives Geq = G*(1 - x + x) = G for any x
    low = dict(BASE, rhog=BASE["rhol"], x=0.1)
    high = dict(BASE, rhog=BASE["rhol"], x=0.8)
    assert h_boiling_Yan_Lin(**low) == pytest.approx(h_boiling_Yan_Lin(**high), rel=1e-12)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is a flow area (2*width*amplitude) and m/A_flow must be a mass flux.
# LOOKS WRONG: the example is presented as ordinary use, I would expect inputs inside the stated range, because it gives Re_eq of about 3.6 (claimed range 2000-10000) and G = 0.1 kg/m^2/s (data taken at 55 and 70).
# LOOKS WRONG: Dh is given as 4*lambda/phi, I would expect 4*amplitude/phi (or an explicit definition of lambda as the amplitude), because lambda commonly denotes corrugation wavelength and A_ch is written in terms of amplitude.
