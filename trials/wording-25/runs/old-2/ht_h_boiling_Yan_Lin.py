import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Base case, chosen so that the documented equations give round numbers:
#   G      = m/A = 0.1/0.002 = 50
#   factor = 1 - 1/3 + (1/3)*sqrt(1000/10) = 4
#   G_eq   = 50*4 = 200
#   Re_eq  = 200*0.004/2e-4 = 4000 (inside 2000 to 10000)
#   Re     = 50*0.004/2e-4 = 1000
#   Pr_l   = 4000*2e-4/0.1 = 8, so Pr_l^(1/3) = 2
#   Bo_eq  = 40000/(200*204800) = 1/1024, so Bo_eq^0.3 = 1/8
BASE = dict(m=0.1, x=1.0/3.0, Dh=0.004, rhol=1000.0, rhog=10.0, mul=2e-4,
            kl=0.1, Hvap=204800.0, Cpl=4000.0, q=40000.0,
            A_channel_flow=0.002)

# 1.926*(0.1/0.004)*4000*2*(1/8)/sqrt(1000) = 48150/sqrt(1000)
BASE_H = 1522.6366933710746


def call(**changes):
    return h_boiling_Yan_Lin(**dict(BASE, **changes))


def test_base_case():
    assert call() == pytest.approx(BASE_H, rel=1e-10)


def test_saturated_liquid():
    # x = 0: G_eq = G = 50, Re_eq = Re = 1000, q = 10000 gives Bo_eq = 1/1024
    # h = 1.926*25*1000*2*(1/8)/sqrt(1000) = 12.0375*sqrt(1000)
    assert call(x=0.0, q=10000.0) == pytest.approx(380.65917334276865, rel=1e-10)


def test_saturated_vapor():
    # x = 1: G_eq = 50*10 = 500, Re_eq = 10000, q = 100000 gives Bo_eq = 1/1024
    # h = 1.926*25*10000*2*(1/8)/sqrt(1000) = 120375/sqrt(1000)
    assert call(x=1.0, q=100000.0) == pytest.approx(3806.5917334276865, rel=1e-10)


def test_docstring_example():
    # G = 3e-5/3e-4 = 0.1; factor = 0.6 + 0.4*sqrt(567/18.09) = 2.8394
    # Re_eq = 3.640; Re = 1.282; Pr_l = 3.991; Bo_eq = 0.3913
    # h = 1.926*43*3.640*1.586*0.7546*0.8832 = 318.7
    h = h_boiling_Yan_Lin(m=3E-5, x=.4, Dh=0.002, rhol=567., rhog=18.09,
                          kl=0.086, Cpl=2200, mul=156E-6, Hvap=9E5, q=1E5,
                          A_channel_flow=0.0003)
    assert h == pytest.approx(318.7228565961241, rel=1e-10)


@pytest.mark.parametrize("name, factor, exponent", [
    ("q", 3.0, 0.3),               # Bo_eq^0.3
    ("Hvap", 3.0, -0.3),           # Bo_eq^0.3
    ("Cpl", 3.0, 1.0/3.0),         # Pr_l^(1/3)
    ("kl", 3.0, 2.0/3.0),          # k * k^(-1/3)
    ("mul", 3.0, -1.0/6.0),        # mu^(-1) * mu^(0.5) * mu^(1/3)
    ("Dh", 3.0, -0.5),             # D^(-1) * D * D^(-0.5)
    ("m", 3.0, 0.2),               # G * G^(-0.3) * G^(-0.5)
    ("A_channel_flow", 3.0, -0.2), # inverse of the mass flow dependence
])
def test_power_law_dependence(name, factor, exponent):
    h = call(**{name: BASE[name]*factor})
    assert h == pytest.approx(BASE_H*factor**exponent, rel=1e-10)


def test_depends_on_density_ratio_only():
    assert call(rhol=500.0, rhog=5.0) == pytest.approx(BASE_H, rel=1e-10)


def test_equal_densities_remove_quality_dependence():
    # factor = 1 - x + x = 1, so h matches the x = 0 value at the same q
    expected = 380.65917334276865
    for x in np.linspace(0.1, 0.9, 5):
        h = call(x=float(x), rhog=1000.0, q=10000.0)
        assert h == pytest.approx(expected, rel=1e-10)

# LOOKS WRONG: A_channel_flow is given in [m], I would expect [m^2], because it is width times amplitude and m/A must be a mass flux.
# LOOKS WRONG: the example has Re_eq of about 3.6, I would expect a value within the claimed 2000 < Re_eq < 10000, because it otherwise illustrates extrapolation far outside the correlation.
# NOT SETTLED: m is only "mass flow rate" while A_channel_flow appears to be the area of one channel; should m be the flow per channel or the total for the fluid across all its channels?
