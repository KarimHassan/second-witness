import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


def base_inputs():
    # G = m/A = 0.1/0.001 = 100 kg/m^2/s
    # sqrt(rhol/rhog) = sqrt(900/9) = 10
    # G_eq = 100*(1 - 0.4 + 0.4*10) = 460
    # Re_eq = 460*0.004/2e-4 = 9200
    # Re = 100*0.004/2e-4 = 2000
    # Pr = 4000*2e-4/0.1 = 8, so Pr^(1/3) = 2
    # Bo_eq = 9200/(460*2e5) = 1e-4, so Bo_eq^0.3 = 10^-1.2
    return dict(m=0.1, x=0.4, Dh=0.004, rhol=900.0, rhog=9.0, mul=2e-4,
                kl=0.1, Hvap=2e5, Cpl=4000.0, q=9200.0, A_channel_flow=0.001)


def test_hand_calculated_point():
    # h = 1.926*(0.1/0.004)*9200*2*10^-1.2*2000^-0.5
    #   = 885960*10^-1.2/sqrt(2000), about 1249.97 W/m^2/K
    expected = 885960.0 * 10**-1.2 / np.sqrt(2000.0)
    assert h_boiling_Yan_Lin(**base_inputs()) == pytest.approx(expected, rel=1e-10)


def test_zero_quality_reduces_to_liquid_mass_flux():
    inputs = base_inputs()
    inputs.update(x=0.0, q=2000.0)
    # G_eq = G = 100; Re_eq = Re = 2000; Bo_eq = 2000/(100*2e5) = 1e-4
    # h = 1.926*25*2000*2*10^-1.2/sqrt(2000) = 192600*10^-1.2/sqrt(2000)
    expected = 192600.0 * 10**-1.2 / np.sqrt(2000.0)
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected, rel=1e-10)


def test_second_quality():
    inputs = base_inputs()
    inputs.update(x=0.2, q=5600.0)
    # G_eq = 100*(0.8 + 0.2*10) = 280; Re_eq = 280*0.004/2e-4 = 5600
    # Bo_eq = 5600/(280*2e5) = 1e-4; Re = 2000
    # h = 1.926*25*5600*2*10^-1.2/sqrt(2000) = 539280*10^-1.2/sqrt(2000)
    expected = 539280.0 * 10**-1.2 / np.sqrt(2000.0)
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected, rel=1e-10)


def test_equal_densities_make_quality_irrelevant():
    low = base_inputs()
    low.update(rhog=900.0, x=0.2)
    high = base_inputs()
    high.update(rhog=900.0, x=0.7)
    # sqrt(rhol/rhog) = 1, so G_eq = G*(1 - x + x) = G for any x
    assert h_boiling_Yan_Lin(**low) == pytest.approx(h_boiling_Yan_Lin(**high), rel=1e-10)


@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),                  # Bo_eq^0.3
    ("Hvap", -0.3),              # Bo_eq^0.3
    ("Cpl", 1.0/3.0),            # Pr^(1/3)
    ("kl", 2.0/3.0),             # kl * kl^(-1/3)
    ("Dh", -0.5),                # Dh^-1 * Dh * Dh^-0.5
    ("mul", -1.0/6.0),           # mul^-1 * mul^(1/3) * mul^0.5
    ("m", 0.2),                  # m * m^-0.3 * m^-0.5
    ("A_channel_flow", -0.2),    # inverse of the m dependence
])
def test_power_law_dependence(name, exponent):
    inputs = base_inputs()
    reference = h_boiling_Yan_Lin(**inputs)
    inputs[name] *= 2.0
    # doubling one input multiplies h by 2^exponent
    assert h_boiling_Yan_Lin(**inputs) / reference == pytest.approx(2.0**exponent, rel=1e-10)


def test_docstring_example():
    # G = 3e-5/3e-4 = 0.1; G_eq = 0.1*(0.6 + 0.4*sqrt(567/18.09)) = 0.28394
    # Re_eq = 3.6403; Re = 1.28205; Pr = 3.9907; Bo_eq = 0.39132
    # h = 1.926*43*3.6403*1.5861*0.75467*0.88318, about 318.72
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0, rhog=18.09,
                               kl=0.086, Cpl=2200.0, mul=156e-6, Hvap=9e5,
                               q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-10)


# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is width times amplitude and m/A_flow must be a mass flux.
# LOOKS WRONG: the example has Re_eq of about 3.6 and G of 0.1 kg/m^2/s, I would expect inputs near 2000 < Re_eq < 10000 and G of 55 to 70, because it is far outside the stated validity and test conditions.
# LOOKS WRONG: D_h is written as 4*lambda/phi with lambda undefined, I would expect the amplitude symbol used for A_ch, because lambda commonly denotes corrugation wavelength.

# NOT SETTLED: whether m is the flow through one channel or the whole exchanger; should callers divide the total flow by the number of channels, given that A_ch = 2*width*amplitude describes a single channel?
