import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Base case: G = 0.007/1e-4 = 70; Re = 70*0.005/2e-4 = 1750
# sqrt(rhol/rhog) = sqrt(1200/12) = 10; Pr = 1400*2e-4/0.08 = 3.5
BASE = dict(m=0.007, x=0.5, Dh=0.005, rhol=1200.0, rhog=12.0, mul=2e-4,
            kl=0.08, Hvap=2e5, Cpl=1400.0, q=15400.0, A_channel_flow=1e-4)


def h(**changes):
    return h_boiling_Yan_Lin(**{**BASE, **changes})


def test_documented_example():
    # G = 0.1; Re = 1.28205; factor = 0.6 + 0.4*sqrt(567/18.09) = 2.8394
    # Re_eq = 3.6403; Pr = 3.9907; Bo_eq = 1e5/(0.28394*9e5) = 0.39132
    # h = 1.926*43*3.6403*3.9907**(1/3)*0.39132**0.3/sqrt(1.28205) = 318.7
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0,
                               rhog=18.09, kl=0.086, Cpl=2200.0, mul=156e-6,
                               Hvap=9e5, q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-9)


def test_in_range_two_phase_value():
    # G_eq = 70*(0.5 + 0.5*10) = 385; Re_eq = 385*0.005/2e-4 = 9625
    # Bo_eq = 15400/(385*2e5) = 2e-4
    # h = 1.926*(0.08/0.005)*9625*3.5**(1/3)*(2e-4)**0.3/sqrt(1750) ~ 836.2
    expected = 1.926*16.0*9625.0*3.5**(1/3)*2e-4**0.3/np.sqrt(1750.0)
    assert h() == pytest.approx(expected, rel=1e-9)


def test_zero_quality_value():
    # G = G_eq = 100; Re = Re_eq = 2500; Bo_eq = 15400/(100*2e5) = 7.7e-4
    # h = 1.926*16*2500*3.5**(1/3)*(7.7e-4)**0.3/sqrt(2500) ~ 272.3
    expected = 1.926*16.0*2500.0*3.5**(1/3)*7.7e-4**0.3/50.0
    assert h(m=0.01, x=0.0) == pytest.approx(expected, rel=1e-9)


def test_unit_quality_value():
    # G = 36; Re = 900; G_eq = 36*10 = 360; Re_eq = 9000
    # Bo_eq = 15400/(360*2e5)
    # h = 1.926*16*9000*3.5**(1/3)*Bo_eq**0.3/sqrt(900) ~ 1112.5
    expected = 1.926*16.0*9000.0*3.5**(1/3)*(15400.0/7.2e7)**0.3/30.0
    assert h(m=0.0036, x=1.0) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("x", [0.1, 0.3, 0.8])
def test_quality_dependence(x):
    # factor F = 1 - x + 10x = 1 + 9x
    # h is proportional to G_eq * G_eq**-0.3 = F**0.7
    expected_ratio = (1.0 + 9.0*x)**0.7
    assert h(x=x)/h(x=0.0) == pytest.approx(expected_ratio, rel=1e-9)


def test_equal_densities_remove_quality_dependence():
    # rhol = rhog gives F = 1 - x + x = 1 for every x
    assert h(rhog=1200.0, x=0.8) == pytest.approx(h(rhog=1200.0, x=0.1), rel=1e-9)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),          # Bo_eq**0.3
    ("Hvap", -0.3),      # Bo_eq**0.3
    ("Cpl", 1/3),        # Pr**(1/3)
    ("kl", 2/3),         # kl * kl**(-1/3)
    ("Dh", -0.5),        # Dh**-1 * Dh * Dh**-0.5
    ("mul", -1/6),       # mul**-1 * mul**(1/3) * mul**0.5
    ("m", 0.2),          # G * G**-0.3 * G**-0.5
    ("A_channel_flow", -0.2),  # G is proportional to 1/A
])
def test_power_law_dependence(name, exponent):
    # doubling one input multiplies h by 2**exponent
    ratio = h(**{name: 2.0*BASE[name]})/h()
    assert ratio == pytest.approx(2.0**exponent, rel=1e-9)


def test_only_mass_flux_matters():
    # m and A both tripled leaves G = m/A unchanged
    assert h(m=0.021, A_channel_flow=3e-4) == pytest.approx(h(), rel=1e-9)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is width times amplitude and G = m/A_flow is a mass flux.
# LOOKS WRONG: Dh = 4*lambda/phi leaves lambda undefined (usually wavelength), I would expect 4*amplitude/phi, matching A_ch = 2*width*amplitude, or a wavelength could be passed in and give a wrong Dh.
# LOOKS WRONG: The example has Re_eq of about 3.6, G = 0.1 kg/m^2/s and q = 100 kW/m^2, I would expect inputs near 2000 < Re_eq < 10000, G of 55-70 and q of 11-15 kW/m^2, because its output is far outside the correlation's basis.
# NOT SETTLED: m is only called "Mass flow rate" while A_channel_flow reads as one channel's area, so is m the flow per channel or the total for the exchanger?
