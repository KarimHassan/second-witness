import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G0 = 9.80665  # standard gravity, m/s^2

# Most cases keep both the liquid-only and gas-only flows laminar. There the
# Darcy friction factor is 64/Re, so each single-phase drop is exactly
# Hagen-Poiseuille: dP = 128*mu*m*L/(pi*rho*D^4).


def laminar_dp(m, rho, mu, D, L):
    return 128.0 * mu * m * L / (np.pi * rho * D**4)


def expected_laminar(m, x, rhol, rhog, mul, mug, sigma, D, L):
    dp_lo = laminar_dp(m, rhol, mul, D, L)
    Y2 = laminar_dp(m, rhog, mug, D, L) / dp_lo
    G = m / (np.pi / 4.0 * D**2)
    rho_tp = 1.0 / ((1.0 - x) / rhol + x / rhog)
    Fr = G**2 / (G0 * D * rho_tp**2)
    We = G**2 * D / (sigma * rho_tp)
    bracket = (1.0 + 2.0 * x**1.17 * (Y2 - 1.0)
               + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    phi2 = Y2 * x**3 + (1.0 - x**2.59)**0.632 * bracket
    return dp_lo * phi2


BASE = dict(m=1e-4, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
            sigma=0.0487, D=0.01)
# G = 1e-4/(pi/4*0.01^2) = 1.27324; Re_lo = 70.7, Re_go = 909 (both laminar)
# dP_lo = 128*180e-6*1e-4/(pi*915*1e-8) = 0.080151 Pa (L = 1)
# Y^2 = (14/180)*(915/2.67) = 26.654


@pytest.mark.parametrize("x, approx_value", [
    # rho_tp=26.017, Fr=0.024423, We=0.012795
    # bracket = 1 + 3.4688 + 0.00140 = 4.4702
    # phi2 = 0.02665 + 0.99837*4.4702 = 4.4896; dP = 0.080151*4.4896
    (0.1, 0.35985),
    # rho_tp=5.3244, Fr=0.58312, We=0.062520
    # bracket = 1 + 22.799 + 0.00479 = 23.804
    # phi2 = 3.3318 + 0.89156*23.804 = 24.554; dP = 0.080151*24.554
    (0.5, 1.9680),
    # rho_tp=2.9657, Fr=1.8795, We=0.11224
    # bracket = 1 + 45.357 + 0.00757 = 46.364
    # phi2 = 19.431 + 0.40453*46.364 = 38.186; dP = 0.080151*38.186
    (0.9, 3.0607),
])
def test_laminar_two_phase(x, approx_value):
    result = Xu_Fang(x=x, L=1.0, **BASE)
    assert np.isclose(result, approx_value, rtol=1e-3, atol=0)
    assert np.isclose(result, expected_laminar(x=x, L=1.0, **BASE),
                      rtol=1e-4, atol=0)


def test_viscous_case_with_larger_froude_weber_term():
    kw = dict(m=0.02, x=0.3, rhol=900.0, rhog=20.0, mul=0.01, mug=0.001,
              sigma=0.02, D=0.02, L=2.0)
    # G = 63.662; Re_lo = 127, Re_go = 1273
    # dP_lo = 128*0.01*0.02*2/(pi*900*0.02^4) = 113.18; Y^2 = 0.1*45 = 4.5
    # rho_tp=63.380, Fr=5.1441, We=63.946
    # bracket = 1 + 1.7113 + 0.07206 = 2.7834
    # phi2 = 0.1215 + 0.97181*2.7834 = 2.8264; dP = 113.18*2.8264 = 319.9
    result = Xu_Fang(**kw)
    assert np.isclose(result, 319.9, rtol=1e-3, atol=0)
    assert np.isclose(result, expected_laminar(**kw), rtol=1e-4, atol=0)


def test_all_gas_equals_gas_only_drop():
    # x=1: phi2 = Y^2, so dP = dP_go = 128*14e-6*1e-4/(pi*2.67*1e-8) = 2.1363 Pa
    expected = laminar_dp(1e-4, 2.67, 14e-6, 0.01, 1.0)
    assert np.isclose(Xu_Fang(x=1.0, L=1.0, **BASE), expected,
                      rtol=1e-8, atol=0)


def test_pressure_drop_proportional_to_length():
    # both single-phase drops scale with L, so dP(3.5 m) = 3.5*dP(1 m)
    one = Xu_Fang(x=0.4, L=1.0, **BASE)
    longer = Xu_Fang(x=0.4, L=3.5, **BASE)
    assert np.isclose(longer, 3.5 * one, rtol=1e-10, atol=0)


def test_roughness_has_no_effect_in_laminar_flow():
    # f = 64/Re does not depend on roughness
    smooth = Xu_Fang(x=0.4, roughness=0.0, **BASE)
    rough = Xu_Fang(x=0.4, roughness=1e-4, **BASE)
    assert np.isclose(rough, smooth, rtol=1e-10, atol=0)


def test_documented_turbulent_example():
    # G=305.58, Y^2 about 212, dP_lo about 18.9 Pa (smooth pipe)
    # rho_tp=26.017, Fr=281.3, We=3685
    # phi2 about 0.212 + 0.99837*(1 + 28.53 + 2.21) = 31.9; dP about 604 Pa
    result = Xu_Fang(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
                     mug=14e-6, sigma=0.0487, D=0.05, roughness=0.0, L=1.0)
    assert np.isclose(result, 604.059563211, rtol=1e-8, atol=0)


# LOOKS WRONG: the term 0.00775*x^-0.475*Fr^0.535*We^0.188 is inside (1-x^2.59)^0.632*[...], so phi_lo^2 grows without bound as x -> 0; I would expect it to approach 1 (liquid-only flow), so the exponent or form should be checked against the paper.
# NOT SETTLED: the turbulent friction factor for dP_lo and dP_go, especially in rough pipes, is not named; which correlation should be used (e.g. Colebrook or the one in Xu and Fang's paper)?
