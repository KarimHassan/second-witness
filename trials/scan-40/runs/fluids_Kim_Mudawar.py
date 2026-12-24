import numpy as np
import pytest

from fluids.two_phase import Kim_Mudawar


def friction_factor(Re):
    # Darcy friction factor: 64/Re, then 0.316 Re^-0.25 (Blasius), then 0.184 Re^-0.2
    if Re < 2000:
        return 64.0 / Re
    if Re < 20000:
        return 0.316 * Re**-0.25
    return 0.184 * Re**-0.2


def single_phase_dP(G, rho, mu, D, L):
    # Darcy-Weisbach: dP = fd * (L/D) * G^2 / (2 rho), with Re = G D / mu
    return friction_factor(G * D / mu) * L / D * G**2 / (2.0 * rho)


def expected_dP(m, x, rhol, rhog, mul, mug, sigma, D, L):
    G = m / (np.pi * D**2 / 4.0)
    Re_l = G * (1.0 - x) * D / mul
    Re_g = G * x * D / mug
    Re_lo = G * D / mul
    Su_go = rhog * sigma * D / mug**2
    ratio = rhol / rhog
    if Re_l >= 2000 and Re_g >= 2000:
        C = 0.39 * Re_lo**0.03 * Su_go**0.10 * ratio**0.35
    elif Re_l >= 2000:
        C = 8.7e-4 * Re_lo**0.17 * Su_go**0.50 * ratio**0.14
    elif Re_g >= 2000:
        C = 0.0015 * Re_lo**0.59 * Su_go**0.19 * ratio**0.36
    else:
        C = 3.5e-5 * Re_lo**0.44 * Su_go**0.50 * ratio**0.48
    dP_l = single_phase_dP(G * (1.0 - x), rhol, mul, D, L)
    dP_g = single_phase_dP(G * x, rhog, mug, D, L)
    X = np.sqrt(dP_l / dP_g)
    return dP_l * (1.0 + C / X + 1.0 / X**2)


def make_inputs(G, x, D=1e-3, L=1.0):
    return dict(m=G * np.pi * D**2 / 4.0, x=x, rhol=1000.0, rhog=10.0,
                mul=1e-3, mug=1e-5, sigma=0.07, D=D, L=L)


def test_laminar_liquid_laminar_gas():
    # G=500, x=0.02: Re_l=490, Re_g=1000, Re_lo=500, Su_go=7000, rho ratio=100
    # C = 3.5e-5 * 500^0.44 * 7000^0.50 * 100^0.48
    # dP_l = 64/490 * 1000 * 490^2/2000; dP_g = 64/1000 * 1000 * 10^2/20 = 320
    # X^2 = dP_l/dP_g; dP = dP_l * (1 + C/X + 1/X^2)
    dP_l = 64 / 490 * 1000 * 490**2 / 2000
    dP_g = 320.0
    C = 3.5e-5 * 500**0.44 * 7000**0.50 * 100**0.48
    expected = dP_l + C * np.sqrt(dP_l * dP_g) + dP_g
    assert Kim_Mudawar(**make_inputs(500.0, 0.02)) == pytest.approx(expected, rel=1e-9)


def test_laminar_liquid_turbulent_gas_blasius():
    # G=500, x=0.1: Re_l=450, Re_g=5000, Re_lo=500
    # C = 0.0015 * 500^0.59 * 7000^0.19 * 100^0.36
    # dP_l = 64/450 * 1000 * 450^2/2000
    # dP_g = 0.316*5000^-0.25 * 1000 * 50^2/20
    dP_l = 64 / 450 * 1000 * 450**2 / 2000
    dP_g = 0.316 * 5000**-0.25 * 1000 * 50**2 / 20
    C = 0.0015 * 500**0.59 * 7000**0.19 * 100**0.36
    expected = dP_l + C * np.sqrt(dP_l * dP_g) + dP_g
    assert Kim_Mudawar(**make_inputs(500.0, 0.1)) == pytest.approx(expected, rel=1e-9)


def test_turbulent_liquid_laminar_gas():
    # G=5000, x=0.002: Re_l=4990, Re_g=1000, Re_lo=5000
    # C = 8.7e-4 * 5000^0.17 * 7000^0.50 * 100^0.14
    # dP_l = 0.316*4990^-0.25 * 1000 * 4990^2/2000
    # dP_g = 64/1000 * 1000 * 10^2/20 = 320
    dP_l = 0.316 * 4990**-0.25 * 1000 * 4990**2 / 2000
    dP_g = 320.0
    C = 8.7e-4 * 5000**0.17 * 7000**0.50 * 100**0.14
    expected = dP_l + C * np.sqrt(dP_l * dP_g) + dP_g
    assert Kim_Mudawar(**make_inputs(5000.0, 0.002)) == pytest.approx(expected, rel=1e-9)


def test_turbulent_liquid_turbulent_gas():
    # G=5000, x=0.1: Re_l=4500, Re_g=50000, Re_lo=5000
    # C = 0.39 * 5000^0.03 * 7000^0.10 * 100^0.35
    # dP_l = 0.316*4500^-0.25 * 1000 * 4500^2/2000
    # dP_g = 0.184*50000^-0.2 * 1000 * 500^2/20
    dP_l = 0.316 * 4500**-0.25 * 1000 * 4500**2 / 2000
    dP_g = 0.184 * 50000**-0.2 * 1000 * 500**2 / 20
    C = 0.39 * 5000**0.03 * 7000**0.10 * 100**0.35
    expected = dP_l + C * np.sqrt(dP_l * dP_g) + dP_g
    assert Kim_Mudawar(**make_inputs(5000.0, 0.1)) == pytest.approx(expected, rel=1e-9)


def test_both_phases_above_re_20000():
    # G=40000, x=0.3: Re_l=28000, Re_g=1.2e6, Re_lo=40000
    # dP_l = 0.184*28000^-0.2 * 1000 * 28000^2/2000
    # dP_g = 0.184*1.2e6^-0.2 * 1000 * 12000^2/20
    # C = 0.39 * 40000^0.03 * 7000^0.10 * 100^0.35
    dP_l = 0.184 * 28000**-0.2 * 1000 * 28000**2 / 2000
    dP_g = 0.184 * 1.2e6**-0.2 * 1000 * 12000**2 / 20
    C = 0.39 * 40000**0.03 * 7000**0.10 * 100**0.35
    expected = dP_l + C * np.sqrt(dP_l * dP_g) + dP_g
    assert Kim_Mudawar(**make_inputs(40000.0, 0.3)) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("G, x", [
    (2000.0, 0.025),           # Re_l=1950 (laminar), Re_g=5000
    (2050.0 / 0.975, 0.025),   # Re_l=2050 (turbulent), Re_g about 5256
    (5000.0, 0.0039),          # Re_g=1950 (laminar), Re_l about 4980
    (5000.0, 0.0041),          # Re_g=2050 (turbulent), Re_l about 4980
])
def test_either_side_of_critical_reynolds(G, x):
    # dP = dP_l*(1 + C/X + 1/X^2), with C and fd chosen by the Re listed above
    inputs = make_inputs(G, x)
    assert Kim_Mudawar(**inputs) == pytest.approx(expected_dP(**inputs), rel=1e-9)


def test_documented_example_inputs_follow_equation():
    # G=305.58, Re_l=76394, Re_g=109135, Re_lo=84883, Su_go=3.317e7
    # dP_l=16.05, dP_g=63.24, C=23.89, X=0.5038, phi_l^2=52.36, dP about 840.4
    inputs = dict(m=0.6, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
                  mug=14e-6, sigma=0.0487, D=0.05, L=1.0)
    result = Kim_Mudawar(**inputs)
    assert result == pytest.approx(expected_dP(**inputs), rel=1e-9)
    assert result == pytest.approx(840.41377967, rel=1e-8)


def test_pressure_drop_proportional_to_length():
    # Each single-phase dP is proportional to L and C is independent of L,
    # so dP(L=2.5) = 2.5 * dP(L=1)
    base = Kim_Mudawar(**make_inputs(5000.0, 0.1, L=1.0))
    longer = Kim_Mudawar(**make_inputs(5000.0, 0.1, L=2.5))
    assert longer == pytest.approx(2.5 * base, rel=1e-9)


def test_default_length_is_one_metre():
    # Documented default L=1.0
    inputs = make_inputs(5000.0, 0.1)
    expected = expected_dP(**inputs)
    del inputs["L"]
    assert Kim_Mudawar(**inputs) == pytest.approx(expected, rel=1e-9)


def test_zero_quality_is_liquid_only():
    # As x->0, dP_g->0 and C*sqrt(dP_l*dP_g)->0, so dP->dP_l
    # G=500: Re=500, dP = 64/500 * 1000 * 500^2/2000 = 16000 Pa
    assert Kim_Mudawar(**make_inputs(500.0, 0.0)) == pytest.approx(16000.0, rel=1e-9)


def test_unit_quality_is_gas_only():
    # As x->1, dP_l->0 and C*sqrt(dP_l*dP_g)->0, so dP->dP_g
    # G=500: Re_g=50000, dP = 0.184*50000^-0.2 * 1000 * 500^2/20
    expected = 0.184 * 50000**-0.2 * 1000 * 500**2 / 20
    assert Kim_Mudawar(**make_inputs(500.0, 1.0)) == pytest.approx(expected, rel=1e-9)

# NOT SETTLED: "up to Re=2000" and "above Re = 20000" do not clearly assign the exact boundary values; which friction factor and C apply at Re exactly 2000 (I would expect turbulent, Re >= 2000), and which friction factor at exactly 20000?
