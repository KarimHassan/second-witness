import numpy as np
import pytest

from fluids.two_phase import Chen_Friedel, Friedel

G0 = 9.80665  # standard gravity; tolerances below are insensitive to 9.81


def mass_flow(G, D):
    # m = G*pi*D^2/4
    return G * np.pi * D**2 / 4


def bond(rhol, rhog, sigma, D):
    # Documented: Bo = g*(rhol - rhog)*D^2/(4*sigma)
    return G0 * (rhol - rhog) * D**2 / (4 * sigma)


def test_low_bond_all_gas_laminar_absolute_value():
    D, G = 0.001, 20.0
    # Re_g = 20*0.001/2e-5 = 1000 (x = 1); Re_lo = 20*0.001/1e-3 = 20
    # At x = 1, Friedel reduces to gas-only Darcy-Weisbach, laminar f = 64/Re:
    # dP_Friedel = 32*mug*G*L/(rhog*D^2) = 32*2e-5*20*1/(10*1e-6) = 1280 Pa
    # Bo = 9.80665*990*1e-6/(4*0.05) = 0.04854 (< 2.5)
    # Omega = 0.0333*20^0.45/(1000^0.09*(1 + 0.4*exp(-0.04854)))
    Bo = bond(1000.0, 10.0, 0.05, D)
    omega = 0.0333 * 20.0**0.45 / (1000.0**0.09 * (1 + 0.4 * np.exp(-Bo)))
    expected = 1280.0 * omega
    result = Chen_Friedel(m=mass_flow(G, D), x=1.0, rhol=1000.0, rhog=10.0,
                          mul=1e-3, mug=2e-5, sigma=0.05, D=D)
    assert result == pytest.approx(expected, rel=1e-3)


def test_high_bond_all_gas_laminar_absolute_value():
    D, G = 0.005, 5.0
    # Re_go = 5*0.005/2e-5 = 1250 (laminar)
    # dP_Friedel = 32*2e-5*5*1/(10*25e-6) = 12.8 Pa
    # Bo = 9.80665*990*25e-6/(4*0.02) = 3.034 (>= 2.5)
    # We = G^2*D/(sigma*rho_h) = 25*0.005/(0.02*10) = 0.625
    # Omega = 0.625^0.2/(2.5 + 0.06*3.034)
    Bo = bond(1000.0, 10.0, 0.02, D)
    expected = 12.8 * 0.625**0.2 / (2.5 + 0.06 * Bo)
    result = Chen_Friedel(m=mass_flow(G, D), x=1.0, rhol=1000.0, rhog=10.0,
                          mul=1e-3, mug=2e-5, sigma=0.02, D=D)
    assert result == pytest.approx(expected, rel=1e-3)


def test_high_bond_all_liquid_laminar_absolute_value():
    D, G = 0.005, 200.0
    # Re_lo = 200*0.005/1e-3 = 1000 (laminar)
    # At x = 0, dP_Friedel = 32*mul*G*L/(rhol*D^2)
    #                      = 32*1e-3*200*1/(1000*25e-6) = 256 Pa
    # Bo = 3.034; We = 200^2*0.005/(0.02*1000) = 10
    # Omega = 10^0.2/(2.5 + 0.06*3.034)
    Bo = bond(1000.0, 10.0, 0.02, D)
    expected = 256.0 * 10.0**0.2 / (2.5 + 0.06 * Bo)
    result = Chen_Friedel(m=mass_flow(G, D), x=0.0, rhol=1000.0, rhog=10.0,
                          mul=1e-3, mug=2e-5, sigma=0.02, D=D)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("x", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("roughness", [0.0, 1e-5])
def test_high_bond_two_phase_multiplier(x, roughness):
    D, G = 0.005, 300.0
    kwargs = dict(m=mass_flow(G, D), x=x, rhol=1000.0, rhog=10.0, mul=1e-3,
                  mug=2e-5, sigma=0.02, D=D, roughness=roughness, L=2.0)
    # Bo = 9.80665*990*25e-6/0.08 = 3.034
    # rho_h = 1/(x/10 + (1 - x)/1000); We = 300^2*0.005/(0.02*rho_h)
    # Omega = We^0.2/(2.5 + 0.06*Bo)
    rho_h = 1 / (x / 10.0 + (1 - x) / 1000.0)
    We = G**2 * D / (0.02 * rho_h)
    omega = We**0.2 / (2.5 + 0.06 * bond(1000.0, 10.0, 0.02, D))
    expected = Friedel(**kwargs) * omega
    assert Chen_Friedel(**kwargs) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("roughness", [0.0, 1e-5])
def test_low_bond_all_gas_turbulent_multiplier(roughness):
    D, G = 0.002, 400.0
    kwargs = dict(m=mass_flow(G, D), x=1.0, rhol=1000.0, rhog=10.0, mul=1e-3,
                  mug=2e-5, sigma=0.05, D=D, roughness=roughness, L=1.5)
    # Re_lo = 400*0.002/1e-3 = 800; Re_g = 400*0.002/2e-5 = 40000
    # Bo = 9.80665*990*4e-6/0.2 = 0.1942
    # Omega = 0.0333*800^0.45/(40000^0.09*(1 + 0.4*exp(-Bo)))
    Bo = bond(1000.0, 10.0, 0.05, D)
    omega = 0.0333 * 800.0**0.45 / (40000.0**0.09 * (1 + 0.4 * np.exp(-Bo)))
    expected = Friedel(**kwargs) * omega
    assert Chen_Friedel(**kwargs) == pytest.approx(expected, rel=1e-3)


def test_pressure_drop_proportional_to_length():
    kwargs = dict(m=0.0005, x=0.9, rhol=950.0, rhog=1.4, mul=1e-3, mug=1e-5,
                  sigma=0.02, D=0.003)
    # dP_Friedel is proportional to L and Omega has no L: dP(3 m) = 3*dP(1 m)
    assert Chen_Friedel(L=3.0, **kwargs) == pytest.approx(
        3 * Chen_Friedel(L=1.0, **kwargs), rel=1e-9)

# NOT SETTLED: Is Re_g (Bo < 2.5) G*x*D/mug or the gas-only G*D/mug? I would expect G*x*D/mug; the two differ by a factor of x^-0.09 in the result for x < 1, so low-Bo cases are tested only at x = 1.
# NOT SETTLED: What should be returned at x = 0 with Bo < 2.5? With Re_g = G*x*D/mug, Omega diverges as x goes to 0 instead of tending to a single-phase liquid result.
# NOT SETTLED: Which friction factor and laminar-turbulent transition does dP_Friedel use? This changes results near or above transition; absolute values here use only clearly laminar flow, and other tests rely on the library's Friedel.
