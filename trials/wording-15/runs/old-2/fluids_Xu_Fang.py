import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G0 = 9.80665  # standard gravity, m/s^2

# Laminar case: Re_lo = 25.5 and Re_go = 1273, so f = 64/Re for both phases
LAM = dict(m=2e-4, rhol=1000.0, rhog=2.0, mul=1e-3, mug=2e-5,
           sigma=0.05, D=0.01)


def poiseuille(m, rho, mu, D, L):
    # f*(L/D)*G^2/(2*rho), with f = 64/Re, reduces to 128*mu*m*L/(pi*rho*D^4)
    return 128.0*mu*m*L/(np.pi*rho*D**4)


def multiplier(x, Y2, m, rhol, rhog, sigma, D):
    G = m/(np.pi*D**2/4.0)
    rho_tp = 1.0/((1.0 - x)/rhol + x/rhog)
    Fr = G**2/(G0*D*rho_tp**2)
    We = G**2*D/(sigma*rho_tp)
    bracket = (1.0 + 2.0*x**1.17*(Y2 - 1.0)
               + 0.00775*x**-0.475*Fr**0.535*We**0.188)
    return Y2*x**3 + (1.0 - x**2.59)**0.632*bracket


def test_documented_example():
    # Documented output: 604.059563211 Pa
    # Hand check: dP_lo ~ 19.007 Pa, phi_lo^2 ~ 31.78, product ~ 604.1 Pa
    dP = Xu_Fang(m=0.6, x=0.1, rhol=915., rhog=2.67, mul=180E-6, mug=14E-6,
                 sigma=0.0487, D=0.05, roughness=0.0, L=1.0)
    assert dP == pytest.approx(604.059563211, rel=1e-9)


def test_laminar_midquality_hand_value():
    # dP_lo = 128*1e-3*2e-4/(pi*1000*1e-8) = 0.814873 Pa
    # Y^2 = (mug/mul)*(rhol/rhog) = 0.02*500 = 10
    # rho_tp = 1/(0.5/1000 + 0.5/2) = 3.992016
    # G = 2.546479, Fr = 4.14930, We = 0.324876
    # bracket = 1 + 7.99958 + 0.018669 = 9.01825
    # phi^2 = 10*0.125 + 0.891555*9.01825 = 9.29027
    # dP = 0.814873*9.29027 = 7.5704 Pa
    assert Xu_Fang(x=0.5, **LAM) == pytest.approx(7.5704, rel=1e-4)


@pytest.mark.parametrize("x", [0.01, 0.1, 0.3, 0.5, 0.8, 0.95, 0.999])
def test_laminar_quality_sweep(x):
    # dP_lo = 0.814873 Pa, Y^2 = 10, then the documented phi_lo^2
    expected = poiseuille(2e-4, 1000.0, 1e-3, 0.01, 1.0)*multiplier(
        x, 10.0, 2e-4, 1000.0, 2.0, 0.05, 0.01)
    assert Xu_Fang(x=x, **LAM) == pytest.approx(expected, rel=1e-8)


def test_laminar_all_gas():
    # x = 1: phi^2 = Y^2, so dP = dP_go
    # = 128*2e-5*2e-4/(pi*2*1e-8) = 8.14873 Pa
    assert Xu_Fang(x=1.0, **LAM) == pytest.approx(8.14873, rel=1e-5)


def test_length_scales_pressure_drop():
    # dP_lo and dP_go are both proportional to L, so L = 7 gives 7 times dP
    assert Xu_Fang(x=0.4, L=7.0, **LAM) == pytest.approx(
        7.0*Xu_Fang(x=0.4, L=1.0, **LAM), rel=1e-10)


def test_laminar_independent_of_roughness():
    # f = 64/Re has no roughness term
    assert Xu_Fang(x=0.4, roughness=1e-5, **LAM) == pytest.approx(
        Xu_Fang(x=0.4, roughness=0.0, **LAM), rel=1e-10)


@pytest.mark.parametrize("x", [0.05, 0.4, 0.9])
def test_turbulent_consistent_with_single_phase_limits(x):
    m, rhol, rhog, mul, mug = 0.6, 915.0, 2.67, 180e-6, 14e-6
    sigma, D = 0.0487, 0.05
    # At x = 1 the equation gives dP_go. Giving the "gas" the liquid's
    # properties therefore yields dP_lo, whatever turbulent f is used.
    dP_go = Xu_Fang(m, 1.0, rhol, rhog, mul, mug, sigma, D)
    dP_lo = Xu_Fang(m, 1.0, rhol, rhol, mul, mul, sigma, D)
    # expected = dP_lo*phi^2 with Y^2 = dP_go/dP_lo
    expected = dP_lo*multiplier(x, dP_go/dP_lo, m, rhol, rhog, sigma, D)
    assert Xu_Fang(m, x, rhol, rhog, mul, mug, sigma, D) == pytest.approx(
        expected, rel=1e-8)


# LOOKS WRONG: the term 0.00775*x^-0.475*Fr^0.535*We^0.188 grows without bound as x -> 0, so phi_lo^2 does not tend to 1; I would expect the all-liquid limit to recover dP_lo, so the exponent or form should be checked against the paper.

# NOT SETTLED: the single-phase friction factor for rough pipes and near the laminar-turbulent transition is not stated; which correlation and switching Reynolds number should give dP_lo and dP_go?
