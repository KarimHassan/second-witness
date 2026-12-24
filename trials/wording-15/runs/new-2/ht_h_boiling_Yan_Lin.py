import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Base case, chosen so the intermediate values are simple:
#   G     = m/A = 0.03/0.0003 = 100 kg/m^2/s
#   sqrt(rhol/rhog) = sqrt(1200/12) = 10
#   G_eq  = 100*(1 - 0.4 + 0.4*10) = 460
#   Re_eq = 460*0.004/2e-4 = 9200  (inside 2000-10000)
#   Re    = 100*0.004/2e-4 = 2000
#   Pr    = 1500*2e-4/0.1 = 3
#   Bo_eq = 9200/(460*2e5) = 1e-4
BASE = dict(m=0.03, x=0.4, Dh=0.004, rhol=1200.0, rhog=12.0, mul=2e-4,
            kl=0.1, Hvap=2e5, Cpl=1500.0, q=9200.0, A_channel_flow=0.0003)


def test_base_case():
    # h = 1.926*(0.1/0.004) * 9200 * 3^(1/3) * (1e-4)^0.3 * 2000^-0.5
    expected = 1.926*25.0*9200.0*3.0**(1.0/3.0)*10.0**-1.2/np.sqrt(2000.0)
    assert h_boiling_Yan_Lin(**BASE) == pytest.approx(expected, rel=1e-10)


def test_lower_quality():
    # G_eq = 100*(0.8 + 0.2*10) = 280; Re_eq = 280*0.004/2e-4 = 5600
    # Bo_eq = 5600/(280*2e5) = 1e-4; Re = 2000; Pr = 3
    expected = 1.926*25.0*5600.0*3.0**(1.0/3.0)*10.0**-1.2/np.sqrt(2000.0)
    result = h_boiling_Yan_Lin(**dict(BASE, x=0.2, q=5600.0))
    assert result == pytest.approx(expected, rel=1e-10)


def test_zero_quality_reduces_to_liquid_flux():
    # x = 0: G_eq = G = 100; Re_eq = Re = 2000; Bo_eq = 2000/(100*2e5) = 1e-4
    expected = 1.926*25.0*2000.0*3.0**(1.0/3.0)*10.0**-1.2/np.sqrt(2000.0)
    result = h_boiling_Yan_Lin(**dict(BASE, x=0.0, q=2000.0))
    assert result == pytest.approx(expected, rel=1e-10)


def test_documented_example():
    # G = 3e-5/3e-4 = 0.1; G_eq = 0.1*(0.6 + 0.4*sqrt(567/18.09)) = 0.283940
    # Re_eq = 3.64026; Re = 1.28205; Pr = 3.99070; Bo_eq = 0.391319
    # h = 1.926*43*3.64026*1.58617*0.754674/1.13228 = 318.72
    result = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0,
                               rhog=18.09, kl=0.086, Cpl=2200.0, mul=156e-6,
                               Hvap=9e5, q=1e5, A_channel_flow=0.0003)
    assert result == pytest.approx(318.7228565961241, rel=1e-10)


# Each factor is the exponent of that variable after substituting all definitions:
# h ~ (kl/Dh) * (G_eq*Dh/mul) * (Cpl*mul/kl)^(1/3)
#     * (q/(G_eq*Hvap))^0.3 * (G*Dh/mul)^-0.5
@pytest.mark.parametrize("name, exponent", [
    ("q", 0.3),                # Bo_eq^0.3
    ("Hvap", -0.3),            # Bo_eq^0.3
    ("Cpl", 1.0/3.0),          # Pr^(1/3)
    ("kl", 1.0 - 1.0/3.0),     # kl * kl^(-1/3)
    ("Dh", -1.0 + 1.0 - 0.5),  # Dh^-1 * Re_eq * Re^-0.5
    ("mul", -1.0 + 1.0/3.0 + 0.5),  # Re_eq * Pr^(1/3) * Re^-0.5
    ("m", 1.0 - 0.3 - 0.5),    # G_eq * G_eq^-0.3 * G^-0.5
    ("A_channel_flow", -0.2),  # inverse of the mass flow exponent
])
def test_power_law_dependence(name, exponent):
    changed = dict(BASE)
    changed[name] = 1.7*BASE[name]
    ratio = h_boiling_Yan_Lin(**changed)/h_boiling_Yan_Lin(**BASE)
    assert ratio == pytest.approx(1.7**exponent, rel=1e-10)


def test_density_ratio_enters_through_G_eq():
    # rhog = 48: sqrt(1200/48) = 5; G_eq = 100*(0.6 + 0.4*5) = 260
    # h ~ G_eq^(1 - 0.3), with G_eq changing from 460 to 260
    ratio = (h_boiling_Yan_Lin(**dict(BASE, rhog=48.0))
             / h_boiling_Yan_Lin(**BASE))
    assert ratio == pytest.approx((260.0/460.0)**0.7, rel=1e-10)


def test_depends_on_mass_flux_only():
    # Doubling both m and A_channel_flow leaves G = 100 unchanged
    result = h_boiling_Yan_Lin(**dict(BASE, m=0.06, A_channel_flow=0.0006))
    assert result == pytest.approx(h_boiling_Yan_Lin(**BASE), rel=1e-10)


# LOOKS WRONG: Dh is given as 4*lambda/phi, I would expect 4*amplitude/phi, because A_ch = 2*width*amplitude gives that hydraulic diameter and lambda conventionally means the corrugation wavelength.
# LOOKS WRONG: the example uses inputs giving Re_eq of about 3.6 and Bo_eq of about 0.39, I would expect an example with Re_eq within 2000-10000 and a far smaller Bo_eq, because this one is far outside the stated validity of the method.
# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is a flow area (width times amplitude) and m/A must be a mass flux.
# NOT SETTLED: whether m is the flow through one channel or through the whole exchanger, since A_ch = 2*width*amplitude suggests one channel but it is not said. Should m be the per-channel mass flow rate?
# NOT SETTLED: the area basis of the heat flux q. Is it per projected plate area or per developed (corrugated) area?
# WORDING: "in a PHD with 2 channels", should be "in a PHE (plate heat exchanger) with 2 channels".
