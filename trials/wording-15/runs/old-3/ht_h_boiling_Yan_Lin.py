import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Yan_Lin

# Base case, chosen so the arithmetic is simple:
# G = m/A = 0.03/3e-4 = 100 kg/m^2/s
# sqrt(rhol/rhog) = sqrt(1000/10) = 10
# G_eq = 100*(1 - 0.2 + 0.2*10) = 280
# Re_eq = 280*0.004/2e-4 = 5600
# Re = 100*0.004/2e-4 = 2000
# Pr_l = 2000*2e-4/0.05 = 8, so Pr_l^(1/3) = 2
# Bo_eq = 54687.5/(280*2e5) = 1/1024, so Bo_eq^0.3 = 1/8
# k_l/D_h = 0.05/0.004 = 12.5
BASE = dict(m=0.03, x=0.2, Dh=0.004, rhol=1000.0, rhog=10.0, mul=2e-4,
            kl=0.05, Hvap=2e5, Cpl=2000.0, q=54687.5, A_channel_flow=3e-4)

# h = 1.926*12.5*5600*2*(1/8)/sqrt(2000) = 33705/sqrt(2000) = 753.6667
BASE_H = 33705.0 / np.sqrt(2000.0)


def call(**changes):
    return h_boiling_Yan_Lin(**{**BASE, **changes})


def test_base_case():
    assert call() == pytest.approx(BASE_H, rel=1e-12)


def test_documented_example():
    # G = 0.1, G_eq = 0.28394, Re_eq = 3.640, Re = 1.282, Pr_l = 3.991,
    # Bo_eq = 0.3913; the equation gives about 318.7
    h = h_boiling_Yan_Lin(m=3e-5, x=0.4, Dh=0.002, rhol=567.0, rhog=18.09,
                          kl=0.086, Cpl=2200, mul=156e-6, Hvap=9e5, q=1e5,
                          A_channel_flow=0.0003)
    assert h == pytest.approx(318.7228565961241, rel=1e-10)


def test_all_liquid_quality():
    # x = 0: G_eq = G = 100, Re_eq = Re = 2000
    # q = 100*2e5/1024 = 19531.25, so Bo_eq^0.3 = 1/8
    # h = 1.926*12.5*2000*2*(1/8)/sqrt(2000) = 12037.5/sqrt(2000)
    assert call(x=0.0, q=19531.25) == pytest.approx(
        12037.5 / np.sqrt(2000.0), rel=1e-12)


def test_all_vapor_quality():
    # x = 1: G_eq = 100*10 = 1000, Re_eq = 20000, Re = 2000
    # q = 1000*2e5/1024 = 195312.5, so Bo_eq^0.3 = 1/8
    # h = 1.926*12.5*20000*2*(1/8)/sqrt(2000) = 120375/sqrt(2000)
    assert call(x=1.0, q=195312.5) == pytest.approx(
        120375.0 / np.sqrt(2000.0), rel=1e-12)


def test_equal_densities():
    # rhog = rhol: G_eq = G = 100 for any x; same result as the x = 0 case
    # h = 12037.5/sqrt(2000)
    assert call(x=0.7, rhog=1000.0, q=19531.25) == pytest.approx(
        12037.5 / np.sqrt(2000.0), rel=1e-12)


def test_heat_flux_exponent():
    # h ~ q^0.3
    assert call(q=2 * BASE["q"]) == pytest.approx(BASE_H * 2**0.3, rel=1e-12)


def test_latent_heat_exponent():
    # h ~ Hvap^-0.3
    assert call(Hvap=2 * BASE["Hvap"]) == pytest.approx(
        BASE_H * 2**-0.3, rel=1e-12)


def test_heat_capacity_exponent():
    # h ~ Cpl^(1/3)
    assert call(Cpl=8 * BASE["Cpl"]) == pytest.approx(2 * BASE_H, rel=1e-12)


def test_conductivity_exponent():
    # h ~ kl * kl^(-1/3) = kl^(2/3)
    assert call(kl=8 * BASE["kl"]) == pytest.approx(4 * BASE_H, rel=1e-12)


def test_mass_flow_exponent():
    # h ~ m (Re_eq) * m^-0.3 (Bo_eq) * m^-0.5 (Re) = m^0.2
    assert call(m=2 * BASE["m"]) == pytest.approx(BASE_H * 2**0.2, rel=1e-12)


def test_flow_area_exponent():
    # G = m/A, so h ~ A^-0.2
    assert call(A_channel_flow=2 * BASE["A_channel_flow"]) == pytest.approx(
        BASE_H * 2**-0.2, rel=1e-12)


def test_only_mass_flux_matters():
    # doubling both m and A leaves G = 100 unchanged
    assert call(m=0.06, A_channel_flow=6e-4) == pytest.approx(BASE_H, rel=1e-12)


def test_hydraulic_diameter_exponent():
    # h ~ Dh^-1 * Dh (Re_eq) * Dh^-0.5 (Re) = Dh^-0.5
    assert call(Dh=4 * BASE["Dh"]) == pytest.approx(BASE_H / 2, rel=1e-12)


def test_viscosity_exponent():
    # h ~ mul^-1 (Re_eq) * mul^(1/3) (Pr) * mul^0.5 (Re) = mul^(-1/6)
    assert call(mul=64 * BASE["mul"]) == pytest.approx(BASE_H / 2, rel=1e-12)

# LOOKS WRONG: A_channel_flow is given in [m], but I would expect [m^2], since it is 2*width*amplitude and m/A must be a mass flux.
# LOOKS WRONG: the example has Re_eq of about 3.6 and G = 0.1 kg/m^2/s, but I would expect inputs within 2000 < Re_eq < 10000 and near the tested 55-70 kg/m^2/s, since it is far outside the correlation's stated basis.
