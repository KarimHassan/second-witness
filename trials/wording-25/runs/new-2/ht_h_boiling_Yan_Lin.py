import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin


def base_inputs():
    # G = m/A = 0.03/0.0003 = 100 kg/m^2/s
    # Re = G*Dh/mul = 100*0.004/2e-4 = 2000
    # Pr = Cpl*mul/kl = 2000*2e-4/0.05 = 8, so Pr^(1/3) = 2
    # (rhol/rhog)^0.5 = (1000/10)^0.5 = 10
    # G_eq = 100*(1 - 0.4 + 0.4*10) = 460
    # Re_eq = 460*0.004/2e-4 = 9200
    # Bo_eq = q/(G_eq*Hvap) = 89843.75/(460*2e5) = 1/1024, so Bo_eq^0.3 = 1/8
    return dict(m=0.03, x=0.4, Dh=0.004, rhol=1000.0, rhog=10.0, mul=2e-4,
                kl=0.05, Hvap=2e5, Cpl=2000.0, q=89843.75,
                A_channel_flow=0.0003)


def test_hand_calculated_value():
    # h = 1.926*(0.05/0.004)*9200*2*(1/8)*2000^-0.5
    #   = 55372.5/44.72135955 = 1238.166741
    expected = 1238.166741
    assert h_boiling_Yan_Lin(**base_inputs()) == pytest.approx(expected, rel=1e-8)


def test_zero_quality_uses_total_mass_flux():
    inputs = base_inputs()
    # G_eq = G = 100, Re_eq = Re = 2000
    # Bo_eq = 19531.25/(100*2e5) = 1/1024
    inputs.update(x=0.0, q=19531.25)
    # h = 1.926*12.5*2000*2*(1/8)*2000^-0.5 = 24.075*44.72135955/4 = 269.166683
    expected = 269.166683
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected, rel=1e-8)


def test_documented_example():
    # G = 3e-5/0.0003 = 0.1; G_eq = 0.1*(0.6 + 0.4*(567/18.09)^0.5) = 0.28394
    # Re_eq = 3.640; Re = 1.2821; Pr = 3.9907; Bo_eq = 0.39132
    # h = 1.926*43*3.640*3.9907^(1/3)*0.39132^0.3*1.2821^-0.5 = 318.7
    result = h_boiling_Yan_Lin(m=3E-5, x=.4, Dh=0.002, rhol=567., rhog=18.09,
                               kl=0.086, Cpl=2200, mul=156E-6, Hvap=9E5,
                               q=1E5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7, rel=1e-3)


@pytest.mark.parametrize("name, factor, exponent", [
    ("q", 2.0, 0.3),        # Bo_eq^0.3
    ("Hvap", 2.0, -0.3),    # Bo_eq^0.3
    ("Cpl", 2.0, 1.0/3.0),  # Pr^(1/3)
    ("kl", 2.0, 2.0/3.0),   # kl * kl^(-1/3)
    ("m", 2.0, 0.2),        # Re_eq^1 * Bo_eq^0.3 * Re^-0.5: 1 - 0.3 - 0.5
    ("Dh", 2.0, -0.5),      # Dh^-1 * Dh^1 * Dh^-0.5
    ("mul", 2.0, -1.0/6.0), # mul^-1 * mul^(1/3) * mul^0.5
])
def test_power_law_dependence(name, factor, exponent):
    inputs = base_inputs()
    reference = h_boiling_Yan_Lin(**inputs)
    inputs[name] *= factor
    # h_new/h_old = factor^exponent, from the exponents noted above
    expected = reference*factor**exponent
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected, rel=1e-10)


def test_depends_on_mass_flux_not_separately_on_flow_and_area():
    inputs = base_inputs()
    inputs.update(m=0.09, A_channel_flow=0.0009)
    # G = 0.09/0.0009 = 100, unchanged, so h = 1238.166741
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(1238.166741, rel=1e-8)


def test_depends_on_density_ratio_only():
    inputs = base_inputs()
    inputs.update(rhol=500.0, rhog=5.0)
    # rhol/rhog = 100, unchanged, so h = 1238.166741
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(1238.166741, rel=1e-8)


@pytest.mark.parametrize("x", [0.1, 0.25, 0.4])
def test_quality_dependence(x):
    inputs = base_inputs()
    inputs["x"] = x
    # G_eq/G = 1 - x + 10x = 1 + 9x; h is proportional to G_eq^(1 - 0.3) = G_eq^0.7
    # At x = 0.4, G_eq/G = 4.6 and h = 1238.166741
    expected = 1238.166741*np.power((1.0 + 9.0*x)/4.6, 0.7)
    assert h_boiling_Yan_Lin(**inputs) == pytest.approx(expected, rel=1e-8)


# LOOKS WRONG: the example is presented as normal use, but it gives Re_eq of about 3.6 and Bo_eq of about 0.39; I would expect an example inside the claimed 2000 < Re_eq < 10000, since this one is three orders of magnitude below it.
# LOOKS WRONG: A_channel_flow is given in [m]; it should be [m^2], since it is a flow area (2*width*amplitude) and m/A_flow must be a mass flux.
# LOOKS WRONG: the hydraulic diameter is stated as Dh = 4*lambda/phi; I would expect 4*amplitude/phi if lambda denotes the corrugation wavelength, to agree with the amplitude-based flow area 2*width*amplitude.
# WORDING: "in a PHD with 2 channels", it should be "in a PHE (plate heat exchanger) with 2 channels".
