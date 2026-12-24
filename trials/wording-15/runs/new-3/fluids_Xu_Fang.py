import numpy as np
import pytest

from fluids.two_phase import Xu_Fang

G_ACC = 9.80665  # standard gravity, m/s^2


def darcy_friction(Re, rel_rough):
    # Laminar: f = 64/Re. Turbulent: Colebrook,
    # 1/sqrt(f) = -2 log10(eps/D/3.7 + 2.51/(Re sqrt(f))).
    # Only Reynolds numbers well away from transition are used here.
    if Re < 2000:
        return 64.0 / Re
    assert Re > 4000
    s = 7.0  # s = 1/sqrt(f)
    for _ in range(100):
        s = -2.0 * np.log10(rel_rough / 3.7 + 2.51 * s / Re)
    return 1.0 / s**2


def expected_dP(m, x, rhol, rhog, mul, mug, sigma, D, roughness=0.0, L=1.0):
    G = m / (np.pi * D**2 / 4)  # total mass flux
    # Single-phase drops with the whole flow as liquid or as gas
    dP_lo = darcy_friction(G * D / mul, roughness / D) * L / D * G**2 / (2 * rhol)
    dP_go = darcy_friction(G * D / mug, roughness / D) * L / D * G**2 / (2 * rhog)
    Y2 = dP_go / dP_lo
    rho_tp = 1.0 / ((1 - x) / rhol + x / rhog)
    Fr = G**2 / (G_ACC * D * rho_tp**2)
    We = G**2 * D / (sigma * rho_tp)
    phi2 = Y2 * x**3 + (1 - x**2.59)**0.632 * (
        1 + 2 * x**1.17 * (Y2 - 1) + 0.00775 * x**-0.475 * Fr**0.535 * We**0.188)
    return dP_lo * phi2


EXAMPLE = dict(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
               sigma=0.0487, D=0.05, roughness=0.0, L=1.0)

# G = 1e-4/(pi*0.01^2/4) = 1.27324; Re_lo = 12.7, Re_go = 637 (both laminar)
LAMINAR = dict(m=1e-4, rhol=1000.0, rhog=10.0, mul=1e-3, mug=2e-5,
               sigma=0.07, D=0.01)


def test_documented_example():
    # G = 305.577; f_lo = 0.018621, dP_lo = f*(1/0.05)*G^2/(2*915) = 19.003
    # f_go = 0.011473, Y^2 = (f_go/f_lo)*(915/2.67) = 211.15
    # rho_tp = 26.017, Fr = 281.3, We = 3685
    # phi^2 = 211.15*0.001 + 0.998375*(1 + 28.415 + 2.213) = 31.788
    # dP = 19.003*31.788 = 604.06
    assert Xu_Fang(**EXAMPLE) == pytest.approx(604.059563211, rel=1e-4)


def test_laminar_hand_calculation():
    # dP_lo = 32*mul*G*L/(rhol*D^2) = 32*1e-3*1.27324/(1000*1e-4) = 0.407437
    # Y^2 = (mug/mul)*(rhol/rhog) = 0.02*100 = 2
    # 1/rho_tp = 0.5/1000 + 0.5/10 = 0.0505, rho_tp = 19.802
    # Fr = 1.62114/(9.80665*0.01*392.118) = 0.042158
    # We = 1.62114*0.01/(0.07*19.802) = 0.011695
    # bracket = 1 + 2*0.5^1.17*(2-1) + 0.00085785 = 1.88970
    # phi^2 = 2*0.125 + 0.89157*1.88970 = 1.93480
    # dP = 0.407437*1.93480 = 0.78831
    assert Xu_Fang(x=0.5, **LAMINAR) == pytest.approx(0.78831, rel=1e-4)


def test_all_gas_equals_gas_only_drop():
    # x=1: the (1 - x^2.59) factor vanishes, phi^2 = Y^2, so dP = dP_go
    # dP_go = 32*2e-5*1.27324*1/(10*1e-4) = 0.814873
    assert Xu_Fang(x=1.0, **LAMINAR) == pytest.approx(0.814873, rel=1e-5)


@pytest.mark.parametrize("x", [0.001, 0.05, 0.3, 0.7, 0.95, 0.999])
def test_quality_sweep_turbulent(x):
    # Full documented equation, evaluated term by term in expected_dP
    args = dict(EXAMPLE, x=x)
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-4)


@pytest.mark.parametrize("x", [0.01, 0.2, 0.8])
def test_quality_sweep_laminar(x):
    # f = 64/Re for both phases, Y^2 = 2
    args = dict(LAMINAR, x=x)
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-4)


def test_rough_pipe():
    # eps/D = 5e-5/0.05 = 0.001 in the Colebrook equation for both phases
    args = dict(EXAMPLE, roughness=5e-5)
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-4)


def test_high_pressure_small_tube():
    # Different property set: G = 0.02/(pi*0.004^2/4) = 1591.5
    args = dict(m=0.02, x=0.4, rhol=1100.0, rhog=80.0, mul=1.5e-4,
                mug=1.5e-5, sigma=0.006, D=0.004, L=2.5)
    assert Xu_Fang(**args) == pytest.approx(expected_dP(**args), rel=1e-4)


def test_proportional_to_length():
    # dP_lo is proportional to L while phi^2 does not depend on it:
    # dP(L=7) = 7 * dP(L=1)
    base = Xu_Fang(**EXAMPLE)
    assert Xu_Fang(**dict(EXAMPLE, L=7.0)) == pytest.approx(7 * base, rel=1e-10)


def test_defaults_are_smooth_pipe_and_unit_length():
    args = {k: v for k, v in EXAMPLE.items() if k not in ("roughness", "L")}
    assert Xu_Fang(**args) == pytest.approx(Xu_Fang(**EXAMPLE), rel=1e-12)
