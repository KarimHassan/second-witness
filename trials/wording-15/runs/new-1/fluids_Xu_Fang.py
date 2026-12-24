import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G_ACC = 9.80665  # standard gravity, m/s^2

# Inputs of the documented example
BASE = dict(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
            sigma=0.0487, D=0.05, roughness=0.0, L=1.0)


def darcy_friction(Re, rel_rough):
    """Darcy friction factor: 64/Re if laminar, otherwise Colebrook."""
    if Re < 2040.0:
        return 64.0 / Re
    y = 7.0  # y = 1/sqrt(f)
    for _ in range(100):
        y = -2.0 * np.log10(rel_rough / 3.7 + 2.51 * y / Re)
    return y**-2


def single_phase_dP(G, rho, mu, D, roughness, L):
    # Darcy-Weisbach: f * (L/D) * G^2/(2 rho), with Re = G D/mu
    f = darcy_friction(G * D / mu, roughness / D)
    return f * L / D * G**2 / (2.0 * rho)


def expected_dP(m, x, rhol, rhog, mul, mug, sigma, D, roughness=0.0, L=1.0):
    G = m / (np.pi / 4.0 * D**2)
    dP_lo = single_phase_dP(G, rhol, mul, D, roughness, L)  # all mass as liquid
    dP_go = single_phase_dP(G, rhog, mug, D, roughness, L)  # all mass as gas
    Y2 = dP_go / dP_lo
    rho_tp = 1.0 / ((1.0 - x) / rhol + x / rhog)
    Fr = G**2 / (G_ACC * D * rho_tp**2)
    We = G**2 * D / (sigma * rho_tp)
    phi2 = (Y2 * x**3 + (1.0 - x**2.59)**0.632
            * (1.0 + 2.0 * x**1.17 * (Y2 - 1.0)
               + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188))
    return dP_lo * phi2


def test_documented_example():
    # G = 305.58; dP_lo ~ 18.9; Y^2 ~ 212; Fr ~ 281; We ~ 3685
    # phi_lo^2 ~ 0.21 + 0.998*(1 + 28.5 + 2.21) ~ 31.9; dP ~ 604
    assert Xu_Fang(**BASE) == pytest.approx(604.059563211, rel=1e-8)


def test_reference_calculation_matches_documented_example():
    # The equation evaluated here must reproduce the documented number
    assert expected_dP(**BASE) == pytest.approx(604.059563211, rel=1e-7)


@pytest.mark.parametrize("x", [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
def test_quality_sweep(x):
    # expected = dP_lo * phi_lo^2 from the documented equations
    kwargs = dict(BASE, x=x)
    assert Xu_Fang(**kwargs) == pytest.approx(expected_dP(**kwargs), rel=1e-7)


@pytest.mark.parametrize("changes", [
    dict(m=2.0),
    dict(D=0.01, m=0.05),
    dict(sigma=0.01),
    dict(rhol=1200.0, rhog=40.0),
    dict(mul=9e-4, mug=2e-5),
    dict(roughness=1e-4),
    dict(roughness=5e-4, x=0.6),
    dict(L=7.5),
])
def test_parameter_variations(changes):
    # expected = dP_lo * phi_lo^2 from the documented equations
    kwargs = dict(BASE, **changes)
    assert Xu_Fang(**kwargs) == pytest.approx(expected_dP(**kwargs), rel=1e-7)


def test_all_gas_laminar_is_hagen_poiseuille():
    # x = 1: (1 - 1)^0.632 = 0, so phi_lo^2 = Y^2 and dP = dP_go
    # Re_go = 4*0.0004/(pi*0.02*2e-5) = 1273, laminar
    # dP_go = 128 mu m L/(pi rho D^4)
    #       = 128*2e-5*0.0004*1/(pi*2*0.02^4) = 3.2/pi = 1.0185916
    result = Xu_Fang(m=0.0004, x=1.0, rhol=1000.0, rhog=2.0, mul=1e-3,
                     mug=2e-5, sigma=0.07, D=0.02)
    assert result == pytest.approx(3.2 / np.pi, rel=1e-9)


def test_all_gas_turbulent_equals_gas_only_drop():
    # x = 1: dP = dP_go; G = 305.58, Re_go = 1.09e6, f ~ 0.01146, dP ~ 4008
    G = 0.6 / (np.pi / 4.0 * 0.05**2)
    expected = single_phase_dP(G, 2.67, 14e-6, 0.05, 0.0, 1.0)
    assert Xu_Fang(**dict(BASE, x=1.0)) == pytest.approx(expected, rel=1e-7)


def test_both_phases_laminar_two_phase():
    # G = 0.0004/(pi*0.01^2) = 1.273; Re_lo = 25.5, Re_go = 1273: both laminar
    # Y^2 = (mug/rhog)/(mul/rhol) = (2e-5/2)/(1e-3/1000) = 10
    # dP_lo = 128*1e-3*0.0004/(pi*1000*0.02^4) = 0.32/pi
    m, x, D = 0.0004, 0.5, 0.02
    G = m / (np.pi / 4.0 * D**2)
    rho_tp = 1.0 / (0.5 / 1000.0 + 0.5 / 2.0)  # = 1/0.2505
    Fr = G**2 / (G_ACC * D * rho_tp**2)
    We = G**2 * D / (0.07 * rho_tp)
    # phi^2 = 10 x^3 + (1-x^2.59)^0.632 (1 + 2 x^1.17 * 9 + 0.00775 x^-0.475 Fr^0.535 We^0.188)
    phi2 = (10.0 * x**3 + (1.0 - x**2.59)**0.632
            * (1.0 + 18.0 * x**1.17 + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188))
    result = Xu_Fang(m=m, x=x, rhol=1000.0, rhog=2.0, mul=1e-3, mug=2e-5,
                     sigma=0.07, D=D)
    assert result == pytest.approx(0.32 / np.pi * phi2, rel=1e-9)


def test_pressure_drop_proportional_to_length():
    # dP_lo and dP_go are both proportional to L, so Y^2 is unchanged
    # dP(L=10) = 10 * dP(L=1) = 10 * 604.059563211 = 6040.59563211
    assert Xu_Fang(**dict(BASE, L=10.0)) == pytest.approx(6040.59563211, rel=1e-8)


def test_default_roughness_and_length():
    # Defaults roughness=0, L=1 give the documented example value
    kwargs = {k: v for k, v in BASE.items() if k not in ("roughness", "L")}
    assert Xu_Fang(**kwargs) == pytest.approx(604.059563211, rel=1e-8)


# WORDING: "Calculates two-phase pressure drop", the cited correlation and equation give the two-phase frictional pressure drop only.
