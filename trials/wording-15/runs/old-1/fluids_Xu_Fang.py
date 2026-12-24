import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G_ACC = 9.80665  # standard gravity, m/s^2

BASE = dict(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
            sigma=0.0487, D=0.05, roughness=0.0, L=1.0)


def darcy_f(Re, rel_rough):
    """Darcy friction factor: 64/Re if laminar, else Colebrook."""
    if Re < 2000:
        return 64.0 / Re
    s = 7.0  # s = 1/sqrt(f)
    for _ in range(100):
        s = -2.0 * np.log10(rel_rough / 3.7 + 2.51 * s / Re)
    return 1.0 / s**2


def single_phase_dp(G, rho, mu, D, roughness, L):
    # dP = f * (L/D) * G^2 / (2 rho), with Re = G D / mu
    return darcy_f(G * D / mu, roughness / D) * L / D * G**2 / (2.0 * rho)


def expected_dp(m, x, rhol, rhog, mul, mug, sigma, D, roughness=0.0, L=1.0):
    G = m / (np.pi / 4.0 * D**2)
    dp_lo = single_phase_dp(G, rhol, mul, D, roughness, L)
    dp_go = single_phase_dp(G, rhog, mug, D, roughness, L)
    Y2 = dp_go / dp_lo
    rho_tp = 1.0 / ((1.0 - x) / rhol + x / rhog)
    Fr = G**2 / (G_ACC * D * rho_tp**2)
    We = G**2 * D / (sigma * rho_tp)
    phi2 = Y2 * x**3 + (1.0 - x**2.59)**0.632 * (
        1.0 + 2.0 * x**1.17 * (Y2 - 1.0)
        + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    return dp_lo * phi2


def test_docstring_example():
    # Value printed in the documentation example
    assert Xu_Fang(**BASE) == pytest.approx(604.059563211, rel=1e-8)


def test_example_by_hand():
    # G = 0.6/(pi/4*0.05^2) = 305.577
    # Re_lo = 84883, f = 0.018621; Re_go = 1091348, f = 0.011473
    # dP_lo = 0.018621*20*305.577^2/(2*915) = 19.003
    # dP_go = 0.011473*20*305.577^2/(2*2.67) = 4012.4; Y^2 = 211.15
    # rho_tp = 1/(0.9/915 + 0.1/2.67) = 26.017
    # Fr = 93377.6/(9.80665*0.05*26.017^2) = 281.35
    # We = 93377.6*0.05/(0.0487*26.017) = 3685.0
    # phi^2 = 211.15*0.001 + 0.998375*(1 + 28.416 + 2.214) = 31.790
    # dP = 19.003*31.790 = 604.1
    assert Xu_Fang(**BASE) == pytest.approx(604.1, rel=1e-3)


def test_all_gas_equals_gas_only_drop():
    # x = 1: (1 - 1)^0.632 = 0, so phi^2 = Y^2 and dP = dP_go
    # dP_go = 0.011473*(1/0.05)*305.577^2/(2*2.67) = 4012.4
    kwargs = dict(BASE, x=1.0)
    assert Xu_Fang(**kwargs) == pytest.approx(4012.4, rel=1e-3)


@pytest.mark.parametrize("x", [0.05, 0.3, 0.7, 0.95])
def test_laminar_both_phases(x):
    # m = 0.001: G = 0.001/0.0019635 = 0.50930
    # Re_lo = 141.47, Re_go = 1818.9, both laminar, f = 64/Re
    # dP_lo = (64/141.47)*20*0.50930^2/(2*915) = 1.28242e-3
    # Y^2 = (mug/rhog)/(mul/rhol) = (14/2.67)/(180/915) = 26.652
    kwargs = dict(BASE, m=0.001, x=x)
    G = 0.001 / (np.pi / 4.0 * 0.05**2)
    dp_lo = 64.0 * 180e-6 / (G * 0.05) * 20.0 * G**2 / (2.0 * 915.0)
    Y2 = (14e-6 / 2.67) / (180e-6 / 915.0)
    rho_tp = 1.0 / ((1.0 - x) / 915.0 + x / 2.67)
    Fr = G**2 / (G_ACC * 0.05 * rho_tp**2)
    We = G**2 * 0.05 / (0.0487 * rho_tp)
    phi2 = Y2 * x**3 + (1.0 - x**2.59)**0.632 * (
        1.0 + 2.0 * x**1.17 * (Y2 - 1.0)
        + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    # expected = dP_lo * phi^2, per the documented equations
    assert Xu_Fang(**kwargs) == pytest.approx(dp_lo * phi2, rel=1e-5)


@pytest.mark.parametrize("changes", [
    {"x": 0.01},
    {"x": 0.5},
    {"x": 0.9},
    {"m": 2.0, "x": 0.4},
    {"D": 0.02, "m": 0.2, "x": 0.2},
    {"rhol": 1000.0, "rhog": 20.0, "mul": 1e-3, "mug": 2e-5,
     "sigma": 0.072, "m": 1.5, "x": 0.25},
])
def test_turbulent_matches_documented_equation(changes):
    # expected = dP_lo * phi_lo^2, evaluated term by term in expected_dp
    kwargs = dict(BASE, **changes)
    assert Xu_Fang(**kwargs) == pytest.approx(expected_dp(**kwargs), rel=2e-3)


def test_rough_pipe():
    # roughness/D = 5e-5/0.05 = 0.001, used in Colebrook for dP_lo and dP_go
    kwargs = dict(BASE, roughness=5e-5)
    assert Xu_Fang(**kwargs) == pytest.approx(expected_dp(**kwargs), rel=5e-3)


def test_drop_proportional_to_length():
    # dP_lo and dP_go are both proportional to L, so Y^2 is unchanged
    # and dP(L=7.5) = 7.5*dP(L=1)
    assert Xu_Fang(**dict(BASE, L=7.5)) == pytest.approx(
        7.5 * Xu_Fang(**BASE), rel=1e-10)


# NOT SETTLED: The friction factor behind dP_lo and dP_go is not defined; which smooth, rough and laminar correlations, and which laminar-turbulent transition Reynolds number, are intended?
