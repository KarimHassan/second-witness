import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


def base_inputs(**changes):
    inputs = dict(m=0.09, x=0.3, Dh=0.002, rhol=1200.0, rhog=30.0, mul=2e-4,
                  kl=0.1, Hvap=2e5, Cpl=4000.0, q=6e4, A_channel_flow=3e-4)
    inputs.update(changes)
    return inputs


def expected_h(m, x, Dh, rhol, rhog, mul, kl, Hvap, Cpl, q, A_channel_flow):
    G = m / A_channel_flow
    Geq = G * (1.0 - x + x * np.sqrt(rhol / rhog))
    Re_eq = Geq * Dh / mul
    Re = G * Dh / mul
    Bo_eq = q / (Geq * Hvap)
    Pr = Cpl * mul / kl
    return 1.926 * (kl / Dh) * Re_eq * np.cbrt(Pr) * Bo_eq**0.3 * Re**-0.5


def test_saturated_liquid_hand_calculation():
    # G = 0.09/3e-4 = 300; x = 0 so Geq = G
    # Re = Re_eq = 300*0.002/2e-4 = 3000
    # Pr = 4000*2e-4/0.1 = 8, Pr^(1/3) = 2
    # Bo = 6e4/(300*2e5) = 0.001, Bo^0.3 = 0.12589254
    # h = 1.926*50*3000*2*0.12589254/sqrt(3000) = 1328.0576
    assert h_boiling_Yan_Lin(**base_inputs(x=0.0)) == pytest.approx(1328.0576, rel=1e-6)


def test_saturated_vapor_quality_hand_calculation():
    # G = 0.015/3e-4 = 50; sqrt(1600/16) = 10, so Geq = 500
    # Re = 500, Re_eq = 5000, Pr^(1/3) = 2
    # Bo_eq = 1e5/(500*2e5) = 0.001, Bo_eq^0.3 = 0.12589254
    # h = 1.926*50*5000*2*0.12589254/sqrt(500) = 5421.7724
    result = h_boiling_Yan_Lin(**base_inputs(m=0.015, x=1.0, rhol=1600.0,
                                             rhog=16.0, q=1e5))
    assert result == pytest.approx(5421.7724, rel=1e-6)


def test_intermediate_quality_hand_calculation():
    # G = 0.06/3e-4 = 200; sqrt(900/100) = 3
    # Geq = 200*(0.5 + 0.5*3) = 400
    # Re = 2000, Re_eq = 4000, Pr^(1/3) = 2
    # Bo_eq = 8e4/(400*2e5) = 0.001, Bo_eq^0.3 = 0.12589254
    # h = 1.926*50*4000*2*0.12589254/sqrt(2000) = 2168.7090
    result = h_boiling_Yan_Lin(**base_inputs(m=0.06, x=0.5, rhol=900.0,
                                             rhog=100.0, q=8e4))
    assert result == pytest.approx(2168.7090, rel=1e-6)


def test_documented_example():
    # G = 0.1, Geq = 0.2839407, Re_eq = 3.640265, Re = 1.282051
    # Pr^(1/3) = 1.586170, Bo_eq^0.3 = 0.754674
    # h = 1.926*43*3.640265*1.586170*0.754674/sqrt(1.282051) = 318.72
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0, rhog=18.09,
                               kl=0.086, Cpl=2200.0, mul=156e-6, Hvap=9e5,
                               q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-9)


@pytest.mark.parametrize("x", [0.1, 0.25, 0.5, 0.8])
@pytest.mark.parametrize("m", [0.0165, 0.021, 0.15])
def test_matches_documented_equation(x, m):
    inputs = base_inputs(x=x, m=m, q=13e3)
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected_h(**inputs), rel=1e-10)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),           # from Bo_eq^0.3
    ("Hvap", -0.3),       # from Bo_eq^0.3
    ("Cpl", 1.0/3.0),     # from Pr^(1/3)
    ("kl", 2.0/3.0),      # kl * kl^(-1/3)
    ("Dh", -0.5),         # Dh^(-1 + 1 - 0.5)
    ("mul", -1.0/6.0),    # mul^(-1 + 0.5 + 1/3)
    ("m", 0.2),           # G^(1 - 0.3 - 0.5)
    ("A_channel_flow", -0.2),
])
def test_power_law_dependence(name, exponent):
    inputs = base_inputs()
    scaled = base_inputs()
    scaled[name] *= 2.0
    ratio = h_boiling_Yan_Lin(**scaled) / h_boiling_Yan_Lin(**inputs)
    assert ratio == pytest.approx(2.0**exponent, rel=1e-10)


def test_quality_dependence():
    # sqrt(1600/16) = 10; h is proportional to (Geq/G)^0.7
    # Geq/G = 1 at x = 0 and 5.5 at x = 0.5
    low = h_boiling_Yan_Lin(**base_inputs(x=0.0, rhol=1600.0, rhog=16.0))
    high = h_boiling_Yan_Lin(**base_inputs(x=0.5, rhol=1600.0, rhog=16.0))
    assert high / low == pytest.approx(5.5**0.7, rel=1e-10)


def test_equal_densities_remove_quality_dependence():
    # rhol = rhog gives Geq = G for any quality
    low = h_boiling_Yan_Lin(**base_inputs(x=0.1, rhol=500.0, rhog=500.0))
    high = h_boiling_Yan_Lin(**base_inputs(x=0.8, rhol=500.0, rhog=500.0))
    assert high == pytest.approx(low, rel=1e-12)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], since it is a flow area (2*width*amplitude) and m/A_flow must be a mass flux.
# LOOKS WRONG: the example has Re_eq of about 3.6, G = 0.1 kg/m^2/s and q = 100 kW/m^2, I would expect inputs near the stated 2000 < Re_eq < 10000, 55-70 kg/m^2/s and 11-15 kW/m^2.
# LOOKS WRONG: Dh is given as 4*lambda/phi, I would expect 4*amplitude/phi (or lambda defined as the amplitude), since lambda usually means wavelength and A_ch = 2*width*amplitude implies Dh = 4*amplitude/phi.
# WORDING: "in a PHD" should be "in a PHE" (plate heat exchanger).
