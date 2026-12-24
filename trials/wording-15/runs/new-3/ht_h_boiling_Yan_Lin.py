import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


# Base state, chosen so the intermediate groups are round numbers:
#   G     = m/A = 0.1/0.001 = 100 kg/m^2/s
#   sqrt(rhol/rhog) = sqrt(1000/10) = 10
#   G_eq  = 100*(1 - 0.2 + 0.2*10) = 280
#   Re    = 100*0.004/2e-4 = 2000
#   Re_eq = 280*0.004/2e-4 = 5600
#   Pr    = 1500*2e-4/0.1 = 3
#   Bo_eq = 14000/(280*2e5) = 2.5e-4
BASE = dict(m=0.1, x=0.2, Dh=0.004, rhol=1000.0, rhog=10.0, mul=2e-4,
            kl=0.1, Hvap=2e5, Cpl=1500.0, q=14000.0, A_channel_flow=0.001)


def h(**changes):
    return h_boiling_Yan_Lin(**{**BASE, **changes})


def test_base_state_matches_equation():
    # h = 1.926*(0.1/0.004)*5600*3^(1/3)*(2.5e-4)^0.3*2000^-0.5
    expected = 1.926*25.0*5600.0*3.0**(1.0/3.0)*2.5e-4**0.3/np.sqrt(2000.0)
    assert h() == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    # G = 0.1, G_eq = 0.1*(0.6 + 0.4*sqrt(567/18.09)) = 0.28394
    # Re_eq = 3.640, Re = 1.2821, Pr = 3.991, Bo_eq = 0.3913
    # h = 1.926*43*3.640*3.991^(1/3)*0.3913^0.3/sqrt(1.2821) = 318.7 (hand rounded)
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0,
                               rhog=18.09, kl=0.086, Cpl=2200.0, mul=156e-6,
                               Hvap=9e5, q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-10)
    assert result == pytest.approx(318.7, rel=1e-3)


def test_zero_quality_equivalent_flux_equals_total_flux():
    # G_eq = G = 100, Re_eq = Re = 2000, Bo_eq = 10000/(100*2e5) = 5e-4
    # h = 1.926*25*2000*3^(1/3)*(5e-4)^0.3/sqrt(2000)
    expected = 1.926*25.0*2000.0*3.0**(1.0/3.0)*5e-4**0.3/np.sqrt(2000.0)
    assert h(x=0.0, q=10000.0) == pytest.approx(expected, rel=1e-12)


def test_unit_quality():
    # G = 30, G_eq = 30*10 = 300, Re = 600, Re_eq = 6000
    # Bo_eq = 12000/(300*2e5) = 2e-4
    # h = 1.926*25*6000*3^(1/3)*(2e-4)^0.3/sqrt(600)
    expected = 1.926*25.0*6000.0*3.0**(1.0/3.0)*2e-4**0.3/np.sqrt(600.0)
    assert h(m=0.03, x=1.0, q=12000.0) == pytest.approx(expected, rel=1e-12)


def test_equal_densities_make_quality_irrelevant():
    # sqrt(rhol/rhog) = 1, so G_eq = G*(1 - x + x) = G for any x
    assert h(rhog=1000.0, x=0.1) == pytest.approx(h(rhog=1000.0, x=0.8), rel=1e-12)


def test_only_density_ratio_matters():
    # Densities enter only as rhol/rhog
    assert h(rhol=500.0, rhog=5.0) == pytest.approx(h(), rel=1e-12)


def test_only_mass_flux_matters():
    # m and A_channel_flow enter only as m/A
    assert h(m=0.3, A_channel_flow=0.003) == pytest.approx(h(), rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),            # Bo_eq^0.3
    ("m", 0.2),            # Re_eq^1 * Bo_eq^-0.3 * Re^-0.5: 1 - 0.3 - 0.5
    ("Hvap", -0.3),        # Bo_eq^0.3
    ("Cpl", 1.0/3.0),      # Pr^(1/3)
    ("kl", 2.0/3.0),       # k * k^(-1/3)
    ("mul", -1.0/6.0),     # -1 + 1/3 + 0.5
    ("Dh", -0.5),          # -1 + 1 - 0.5
])
def test_power_law_dependence(name, exponent):
    # h(2*v)/h(v) = 2^exponent
    ratio = h(**{name: 2.0*BASE[name]})/h()
    assert ratio == pytest.approx(2.0**exponent, rel=1e-12)


# LOOKS WRONG: A_channel_flow is given in [m], expected [m^2], since it is width times amplitude and m/A must be a mass flux.
# LOOKS WRONG: Dh is stated as 4*lambda/phi with lambda undefined, expected 4*amplitude/phi to match A_ch = 2*width*amplitude; reading lambda as the corrugation wavelength gives a wrong Dh.
# LOOKS WRONG: the example has Re_eq of about 3.6 and q = 100 kW/m^2, expected inputs within 2000 < Re_eq < 10000 and near 11-15 kW/m^2, since its result is an extrapolation far outside the correlation's basis.

# NOT SETTLED: the area basis of q, and whether the heat flux should be per projected plate area or per developed (corrugated) area.
# NOT SETTLED: the basis of m and A_channel_flow, and whether both are per single channel or totals over all parallel channels of this fluid.

# WORDING: "in a PHD with 2 channels", should be "in a PHE (plate heat exchanger) with 2 channels".
