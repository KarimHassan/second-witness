import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage

# Definitions used for the expected values:
#   G       = m / (pi/4 * D^2)               total mass flux
#   Fr_lo   = G^2 / (g * D * rhol^2)         liquid-only Froude number
#   alpha_h = 1 / (1 + (1-x)/x * rhog/rhol)  homogeneous void fraction
#   alpha   = 1 / (1 + (1 + 2*Fr_lo^-0.2 * alpha_h^3.5) * (1-x)/x * rhog/rhol)

G0 = 9.80665  # standard gravity, m/s^2


def mass_flow_for_froude(Fr, rhol, D, g=G0):
    # Fr = G^2/(g*D*rhol^2)  =>  G = rhol*sqrt(Fr*g*D), and m = G*pi/4*D^2
    return rhol * np.sqrt(Fr * g * D) * np.pi / 4.0 * D**2


def test_documented_example():
    # G = 1/(pi/4*0.09) = 14.1471; Fr = 14.1471^2/(9.80665*0.3*800^2) = 1.06295e-4
    # Fr^-0.2 = 6.23305; alpha_h = 1/(1 + 1.5*0.003125) = 0.995334
    # alpha_h^3.5 = 0.983765; 1 + 2*6.23305*0.983765 = 13.26372
    # alpha = 1/(1 + 13.26372*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800.0, 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-10)


def test_froude_number_of_one():
    m = mass_flow_for_froude(1.0, 1000.0, 0.01)
    # Fr^-0.2 = 1; (1-x)/x = 1; rhog/rhol = 0.01; alpha_h = 1/1.01
    # alpha = 1/(1 + (1 + 2*(1/1.01)^3.5)*0.01), about 0.97128
    expected = 1.0 / (1.0 + (1.0 + 2.0 * (1.0 / 1.01) ** 3.5) * 0.01)
    assert Xu_Fang_voidage(0.5, 1000.0, 10.0, m, 0.01) == pytest.approx(expected, rel=1e-10)


def test_froude_number_of_thirty_two():
    m = mass_flow_for_froude(32.0, 1200.0, 0.008)
    # Fr^-0.2 = 32^-0.2 = 0.5, so 2*Fr^-0.2 = 1
    # (1-x)/x = 0.8/0.2 = 4; rhog/rhol = 60/1200 = 0.05; product = 0.2
    # alpha_h = 1/1.2; alpha = 1/(1 + (1 + (1/1.2)^3.5)*0.2)
    expected = 1.0 / (1.0 + (1.0 + (1.0 / 1.2) ** 3.5) * 0.2)
    assert Xu_Fang_voidage(0.2, 1200.0, 60.0, m, 0.008) == pytest.approx(expected, rel=1e-10)


def test_low_froude_number_in_range():
    m = mass_flow_for_froude(1.0 / 32.0, 900.0, 0.002)
    # Fr^-0.2 = (1/32)^-0.2 = 2, so 2*Fr^-0.2 = 4
    # (1-x)/x = 0.25/0.75 = 1/3; rhog/rhol = 90/900 = 0.1; product = 1/30
    # alpha_h = 1/(1 + 1/30) = 30/31
    # alpha = 1/(1 + (1 + 4*(30/31)^3.5)/30)
    expected = 1.0 / (1.0 + (1.0 + 4.0 * (30.0 / 31.0) ** 3.5) / 30.0)
    assert Xu_Fang_voidage(0.75, 900.0, 90.0, m, 0.002) == pytest.approx(expected, rel=1e-10)


def test_custom_gravity():
    g = 1.62
    m = mass_flow_for_froude(1.0, 1000.0, 0.01, g=g)
    # With this g, Fr = 1; (1-x)/x * rhog/rhol = 1*0.01
    # alpha = 1/(1 + (1 + 2*(1/1.01)^3.5)*0.01)
    expected = 1.0 / (1.0 + (1.0 + 2.0 * (1.0 / 1.01) ** 3.5) * 0.01)
    assert Xu_Fang_voidage(0.5, 1000.0, 10.0, m, 0.01, g=g) == pytest.approx(expected, rel=1e-10)


def test_default_gravity_is_standard_gravity():
    # The default g should give the same result as g = 9.80665 m/s^2
    default = Xu_Fang_voidage(0.3, 1100.0, 30.0, 0.02, 0.01)
    explicit = Xu_Fang_voidage(0.3, 1100.0, 30.0, 0.02, 0.01, g=G0)
    assert default == pytest.approx(explicit, rel=1e-12)


@pytest.mark.parametrize("x", [0.001, 0.05, 0.3, 0.6, 0.95, 0.999])
def test_matches_equation_over_quality(x):
    rhol, rhog, m, D = 1100.0, 30.0, 0.02, 0.01
    G = m / (np.pi / 4.0 * D**2)  # about 254.6 kg/m^2/s
    Fr = G**2 / (G0 * D * rhol**2)  # about 0.546
    ratio = (1.0 - x) / x * rhog / rhol
    alpha_h = 1.0 / (1.0 + ratio)
    expected = 1.0 / (1.0 + (1.0 + 2.0 * Fr**-0.2 * alpha_h**3.5) * ratio)
    assert Xu_Fang_voidage(x, rhol, rhog, m, D) == pytest.approx(expected, rel=1e-10)


def test_all_gas_quality():
    # x = 1: (1-x)/x = 0, so alpha = 1/(1 + 0) = 1
    assert Xu_Fang_voidage(1.0, 1000.0, 10.0, 0.02, 0.01) == pytest.approx(1.0, rel=1e-12)


def test_below_homogeneous_void_fraction():
    # 1 + 2*Fr^-0.2*alpha_h^3.5 > 1, so alpha < alpha_h
    # alpha_h = 1/(1 + (0.7/0.3)*(30/1100)), about 0.9402
    alpha_h = 1.0 / (1.0 + (0.7 / 0.3) * (30.0 / 1100.0))
    result = Xu_Fang_voidage(0.3, 1100.0, 30.0, 0.02, 0.01)
    assert 0.0 < result < alpha_h


# LOOKS WRONG: the example uses x=0.4, rhol=800, rhog=2.5, m=1, D=0.3 as an illustration of the method, I would expect inputs inside the stated ranges, because these give Frlo of about 1.06e-4 (range 0.02 to 145) and rhog/rhol of 0.0031 (range 0.004 to 0.153).
