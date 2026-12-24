import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G_ACC = 9.80665  # standard gravity, m/s^2


def darcy_f(Re, rel_rough):
    # Laminar: f = 64/Re
    if Re < 2000:
        return 64.0 / Re
    # Colebrook: 1/sqrt(f) = -2 log10(e/D/3.7 + 2.51/(Re sqrt(f)))
    y = 7.0
    for _ in range(100):
        y = -2.0 * np.log10(rel_rough / 3.7 + 2.51 * y / Re)
    return 1.0 / y**2


def single_phase_dP(G, rho, mu, D, roughness, L):
    # Darcy-Weisbach: dP = f (L/D) G^2 / (2 rho), Re = G D / mu
    return darcy_f(G * D / mu, roughness / D) * L / D * G**2 / (2.0 * rho)


def expected_dP(m, x, rhol, rhog, mul, mug, sigma, D, roughness=0.0, L=1.0):
    G = m / (np.pi * D**2 / 4.0)
    dP_lo = single_phase_dP(G, rhol, mul, D, roughness, L)
    dP_go = single_phase_dP(G, rhog, mug, D, roughness, L)
    Y2 = dP_go / dP_lo
    rho_tp = 1.0 / ((1.0 - x) / rhol + x / rhog)
    Fr = G**2 / (G_ACC * D * rho_tp**2)
    We = G**2 * D / (sigma * rho_tp)
    phi2 = Y2 * x**3 + (1.0 - x**2.59)**0.632 * (
        1.0 + 2.0 * x**1.17 * (Y2 - 1.0)
        + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    return dP_lo * phi2


EXAMPLE = dict(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
               sigma=0.0487, D=0.05, roughness=0.0, L=1.0)

# Both all-liquid and all-gas flows are laminar:
# G = 1e-4/(pi*0.01^2/4) = 1.2732395 kg/m^2/s
# Re_lo = G*0.01/1e-3 = 12.7; Re_go = G*0.01/1.8e-5 = 707
LAMINAR = dict(m=1e-4, rhol=1000.0, rhog=1.2, mul=1e-3, mug=1.8e-5,
               sigma=0.07, D=0.01)


def test_documented_example():
    # G = 305.577; dP_lo = 19.002; dP_go = 4012.1; Y^2 = 211.14
    # rho_tp = 26.017; Fr = 281.35; We = 3684.9
    # phi^2 = 0.2111 + 0.998375*(1 + 28.415 + 2.214) = 31.789
    # dP = 19.002*31.789 = 604.06
    assert Xu_Fang(**EXAMPLE) == pytest.approx(604.059563211, rel=1e-7)


@pytest.mark.parametrize("x", [0.001, 0.05, 0.3, 0.5, 0.8, 0.99])
def test_laminar_hand_derived(x):
    G = 1e-4 / (np.pi * 0.01**2 / 4.0)
    # dP_lo = 32 mu_l G L/(rho_l D^2) = 32*1e-3*G/(1000*1e-4) = 0.40744 Pa
    dP_lo = 32.0 * 1e-3 * G / (1000.0 * 0.01**2)
    # Y^2 = (mu_g/rho_g)/(mu_l/rho_l) = (1.8e-5/1.2)/(1e-3/1000) = 15
    Y2 = 15.0
    # 1/rho_tp = (1-x)/1000 + x/1.2
    inv_rho = (1.0 - x) / 1000.0 + x / 1.2
    # Fr = G^2 (1/rho_tp)^2/(g D); We = G^2 D (1/rho_tp)/sigma
    Fr = G**2 * inv_rho**2 / (G_ACC * 0.01)
    We = G**2 * 0.01 * inv_rho / 0.07
    # phi^2 = 15 x^3 + (1-x^2.59)^0.632 [1 + 28 x^1.17 + 0.00775 x^-0.475 Fr^0.535 We^0.188]
    phi2 = Y2 * x**3 + (1.0 - x**2.59)**0.632 * (
        1.0 + 28.0 * x**1.17 + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    assert Xu_Fang(x=x, **LAMINAR) == pytest.approx(dP_lo * phi2, rel=1e-7)


def test_all_gas_laminar():
    # x = 1: (1 - 1^2.59) = 0, so phi^2 = Y^2 and dP = dP_go
    # dP_go = 32*1.8e-5*1.2732395/(1.2*0.01^2) = 6.1115498 Pa
    assert Xu_Fang(x=1.0, **LAMINAR) == pytest.approx(6.1115498, rel=1e-6)


def test_all_gas_turbulent():
    args = dict(EXAMPLE, x=1.0)
    G = 0.6 / (np.pi * 0.05**2 / 4.0)
    # dP = dP_go = f_go (L/D) G^2/(2 rho_g), Re_go = G*0.05/14e-6 = 1.09e6
    expected = single_phase_dP(G, 2.67, 14e-6, 0.05, 0.0, 1.0)
    assert Xu_Fang(**args) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("x", [0.01, 0.25, 0.5, 0.75, 0.95])
def test_turbulent_smooth_pipe(x):
    args = dict(EXAMPLE, x=x)
    # documented phi_lo^2 times dP_lo, evaluated term by term in expected_dP
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-7)


@pytest.mark.parametrize("roughness", [1e-5, 1e-4, 5e-4])
def test_turbulent_rough_pipe(roughness):
    args = dict(EXAMPLE, x=0.4, roughness=roughness)
    # Colebrook with e/D = roughness/0.05 for both dP_lo and dP_go
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-7)


def test_pressure_drop_proportional_to_length():
    # dP_lo is proportional to L and phi^2 is independent of L: ratio = 7.5/1
    one = Xu_Fang(**EXAMPLE)
    long = Xu_Fang(**dict(EXAMPLE, L=7.5))
    assert long == pytest.approx(7.5 * one, rel=1e-10)


def test_default_roughness_and_length():
    args = {k: v for k, v in EXAMPLE.items() if k not in ("roughness", "L")}
    # defaults are roughness = 0 and L = 1, the same as the documented example
    assert Xu_Fang(**args) == pytest.approx(604.059563211, rel=1e-7)


def test_surface_tension_dependence():
    base = Xu_Fang(x=0.5, **LAMINAR)
    changed = Xu_Fang(x=0.5, **dict(LAMINAR, sigma=0.02))
    G = 1e-4 / (np.pi * 0.01**2 / 4.0)
    inv_rho = 0.5 / 1000.0 + 0.5 / 1.2
    Fr = G**2 * inv_rho**2 / (G_ACC * 0.01)
    We_base = G**2 * 0.01 * inv_rho / 0.07
    We_new = G**2 * 0.01 * inv_rho / 0.02
    dP_lo = 32.0 * 1e-3 * G / (1000.0 * 0.01**2)
    # only We^0.188 changes:
    # delta = dP_lo (1-x^2.59)^0.632 0.00775 x^-0.475 Fr^0.535 (We_new^0.188 - We_base^0.188)
    delta = (dP_lo * (1.0 - 0.5**2.59)**0.632 * 0.00775 * 0.5**-0.475
             * Fr**0.535 * (We_new**0.188 - We_base**0.188))
    assert changed - base == pytest.approx(delta, rel=1e-6)
