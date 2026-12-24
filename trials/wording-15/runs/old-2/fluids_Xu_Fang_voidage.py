import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage


def mass_flow_for_froude(Fr, rhol, D, g):
    # Fr_lo = G^2/(g D rhol^2), so G = rhol*sqrt(Fr g D) and m = G*pi*D^2/4
    return rhol * np.sqrt(Fr * g * D) * np.pi * D**2 / 4.0


def expected_alpha(x, rhol, rhog, m, D, g=9.80665):
    G = m / (np.pi * D**2 / 4.0)
    Fr_lo = G**2 / (g * D * rhol**2)
    alpha_h = 1.0 / (1.0 + (1.0 - x) / x * rhog / rhol)
    return 1.0 / (1.0 + (1.0 + 2.0 * Fr_lo**-0.2 * alpha_h**3.5)
                  * ((1.0 - x) / x) * (rhog / rhol))


def test_documented_example():
    # G = 1/(pi*0.15^2) = 14.1471; Fr_lo = G^2/(9.80665*0.3*800^2) = 1.06295e-4
    # alpha_h = 1/1.0046875 = 0.995334
    # alpha = 1/(1 + (1 + 2*6.2330*0.983765)*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800.0, 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-9)


def test_unit_froude_number():
    # Fr_lo = 1; (1-x)/x*rhog/rhol = 0.1; alpha_h = 1/1.1
    # alpha_h^3.5 = 0.716350556
    # alpha = 1/(1 + (1 + 2*0.716350556)*0.1) = 1/1.2432701112 = 0.804330444
    m = mass_flow_for_froude(1.0, 1000.0, 0.01, 9.80665)
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=m, D=0.01)
    assert result == pytest.approx(0.804330444, rel=1e-7)


def test_froude_number_32():
    # Fr_lo = 32, so Fr_lo^-0.2 = 0.5
    # alpha = 1/(1 + (1 + 0.716350556)*0.1) = 1/1.1716350556 = 0.853508086
    m = mass_flow_for_froude(32.0, 1000.0, 0.01, 9.80665)
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=m, D=0.01)
    assert result == pytest.approx(0.853508086, rel=1e-7)


def test_custom_gravity_is_used_in_froude_number():
    # m chosen so Fr_lo = 1 at g = 1.62; same arithmetic as the unit case
    # alpha = 0.804330444
    m = mass_flow_for_froude(1.0, 1000.0, 0.01, 1.62)
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=m, D=0.01, g=1.62)
    assert result == pytest.approx(0.804330444, rel=1e-7)


@pytest.mark.parametrize("x, rhol, rhog, m, D", [
    (0.05, 1200.0, 30.0, 0.02, 0.008),
    (0.3, 1100.0, 60.0, 0.005, 0.002),
    (0.7, 600.0, 80.0, 0.1, 0.01),
    (0.95, 950.0, 5.0, 0.5, 0.025),
])
def test_matches_documented_equation(x, rhol, rhog, m, D):
    # expected = [1 + (1 + 2 Fr_lo^-0.2 alpha_h^3.5) (1-x)/x rhog/rhol]^-1
    expected = expected_alpha(x, rhol, rhog, m, D)
    assert Xu_Fang_voidage(x, rhol, rhog, m, D) == pytest.approx(expected, rel=1e-10)


def test_all_vapor():
    # x = 1: (1-x)/x = 0, so alpha = 1/(1 + 0) = 1
    assert Xu_Fang_voidage(1.0, 800.0, 20.0, m=0.1, D=0.01) == pytest.approx(1.0)


def test_low_quality_tends_to_zero():
    # x = 1e-9: (1-x)/x*rhog/rhol is about 2.5e7, so alpha <= 1/2.5e7 = 4e-8
    result = Xu_Fang_voidage(1e-9, 800.0, 20.0, m=0.1, D=0.01)
    assert 0.0 < result <= 4.1e-8

# LOOKS WRONG: the example uses m=1 kg/s and D=0.3 m, giving Fr_lo of about 1.06e-4, but I would expect an example inside the stated range of 0.02 to 145.
# LOOKS WRONG: the example has rhog/rhol = 2.5/800 = 0.003125, but the stated range is 0.004 to 0.153, so an example inside that range would be expected.
# LOOKS WRONG: x is said to be valid from 0 to 1, but the equation divides by x, so x = 0 needs a stated limit (alpha = 0) or should be excluded.
