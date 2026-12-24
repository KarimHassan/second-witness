import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Base case, chosen so the intermediate groups are simple:
#   G     = m/A = 0.02/0.0002 = 100 kg/m^2/s
#   F     = 1 - 0.3 + 0.3*sqrt(1000/10) = 0.7 + 3.0 = 3.7
#   G_eq  = 100*3.7 = 370 kg/m^2/s
#   Re    = 100*0.004/2e-4 = 2000
#   Re_eq = 370*0.004/2e-4 = 7400 (inside 2000 to 10000)
#   Pr    = 4000*2e-4/0.1 = 8, so Pr^(1/3) = 2
#   Bo_eq = 11000/(370*2e5) = 11000/7.4e7
#   kl/Dh = 0.1/0.004 = 25
BASE = dict(m=0.02, x=0.3, Dh=0.004, rhol=1000.0, rhog=10.0, mul=2e-4,
            kl=0.1, Hvap=2e5, Cpl=4000.0, q=11000.0, A_channel_flow=0.0002)

# h = 1.926*(kl/Dh)*Re_eq*Pr^(1/3)*Bo_eq^0.3*Re^-0.5
H_BASE = 1.926*25.0*7400.0*2.0*(11000.0/7.4e7)**0.3/np.sqrt(2000.0)


def call(**changes):
    kwargs = dict(BASE)
    kwargs.update(changes)
    return h_boiling_Yan_Lin(**kwargs)


def test_base_case():
    assert call() == pytest.approx(H_BASE, rel=1e-10)


def test_documented_example():
    h = h_boiling_Yan_Lin(m=3E-5, x=.4, Dh=0.002, rhol=567., rhog=18.09,
                          kl=0.086, Cpl=2200, mul=156E-6, Hvap=9E5, q=1E5,
                          A_channel_flow=0.0003)
    # G = 0.1; F = 0.6 + 0.4*sqrt(567/18.09) = 2.83940; G_eq = 0.283940
    # Re_eq = 3.64026; Re = 1.28205; Pr = 3.99070; Bo_eq = 0.391317
    # h = 1.926*43*3.64026*1.58618*0.75467/1.13228 = 318.72
    assert h == pytest.approx(318.7228565961241, rel=1e-10)


def test_zero_quality_uses_liquid_mass_flux():
    # F = 1, G_eq = 100, Re_eq = Re = 2000, Bo_eq = 11000/(100*2e5) = 5.5e-4
    expected = 1.926*25.0*2000.0*2.0*(5.5e-4)**0.3/np.sqrt(2000.0)
    assert call(x=0.0) == pytest.approx(expected, rel=1e-10)


def test_high_quality():
    # F = 1 - 0.8 + 0.8*10 = 8.2, G_eq = 820, Re_eq = 16400, Re = 2000
    # Bo_eq = 11000/(820*2e5) = 11000/1.64e8
    expected = 1.926*25.0*16400.0*2.0*(11000.0/1.64e8)**0.3/np.sqrt(2000.0)
    assert call(x=0.8) == pytest.approx(expected, rel=1e-10)


def test_equal_densities_make_quality_irrelevant():
    # sqrt(rhol/rhog) = 1, so F = 1 - x + x = 1 for any x
    assert call(x=0.2, rhog=1000.0) == pytest.approx(
        call(x=0.7, rhog=1000.0), rel=1e-10)


def test_only_density_ratio_matters():
    # rhol/rhog = 2000/20 = 100, unchanged from the base case
    assert call(rhol=2000.0, rhog=20.0) == pytest.approx(H_BASE, rel=1e-10)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),                  # Bo_eq^0.3
    ("Hvap", -0.3),              # Bo_eq^0.3
    ("Cpl", 1.0/3.0),            # Pr^(1/3)
    ("kl", 2.0/3.0),             # k * k^(-1/3)
    ("m", 0.2),                  # G^(1 - 0.3 - 0.5)
    ("A_channel_flow", -0.2),    # G = m/A
    ("mul", -1.0/6.0),           # mu^(-1 + 1/3 + 0.5)
    ("Dh", -0.5),                # Dh^(-1 + 1 - 0.5)
])
def test_power_law_exponents(name, exponent):
    # doubling one input multiplies h by 2^exponent
    h = call(**{name: 2.0*BASE[name]})
    assert h == pytest.approx(H_BASE*2.0**exponent, rel=1e-10)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], since it is 2*width*amplitude and G = m/A_flow must be a mass flux.
# LOOKS WRONG: the example has G = 0.1 kg/m^2/s, Re_eq = 3.6 and q = 100 kW/m^2, I would expect inputs near the stated 55-70 kg/m^2/s, 11-15 kW/m^2 and 2000 < Re_eq < 10000, since it is far outside the correlation's basis.
# LOOKS WRONG: D_h is given as 4*lambda/phi with lambda undefined, I would expect 4*amplitude/phi (phi being the enlargement factor), since the flow area is defined using the amplitude and lambda usually denotes wavelength.
