import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage

# Definitions used throughout:
#   alpha   = 1 / (1 + (1 + 2*Fr_lo**-0.2 * alpha_h**3.5) * ((1-x)/x) * (rhog/rhol))
#   alpha_h = 1 / (1 + ((1-x)/x) * (rhog/rhol))       (homogeneous void fraction)
#   Fr_lo   = G**2 / (g * D * rhol**2),  G = m / (pi*D**2/4)


def mass_flow_for_froude(Fr, rhol, D, g):
    # Inverts Fr = G^2/(g D rhol^2): G = rhol*sqrt(Fr g D), m = G*pi*D^2/4
    return rhol * np.sqrt(Fr * g * D) * np.pi * D**2 / 4


def test_unit_froude_number():
    m = mass_flow_for_froude(1.0, rhol=1000.0, D=0.01, g=9.80665)
    # (1-x)/x = 1, rhog/rhol = 0.1, alpha_h = 10/11, Fr^-0.2 = 1
    # (10/11)^3.5 = 0.716350; 1 + 2*0.716350 = 2.432700
    # alpha = 1/(1 + 2.432700*0.1) = 0.804331
    expected = 1 / (1 + (1 + 2 * (10 / 11)**3.5) * 0.1)
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=m, D=0.01)
    assert result == pytest.approx(expected, rel=1e-10)


def test_froude_number_exponent():
    m = mass_flow_for_froude(32.0, rhol=1200.0, D=0.005, g=9.80665)
    # (1-x)/x = 4, rhog/rhol = 0.025, product = 0.1, alpha_h = 10/11
    # Fr^-0.2 = 32^-0.2 = 0.5; 1 + 2*0.5*0.716350 = 1.716350
    # alpha = 1/(1 + 0.171635) = 0.853508
    expected = 1 / (1 + (1 + (10 / 11)**3.5) * 0.1)
    result = Xu_Fang_voidage(0.2, 1200.0, 30.0, m=m, D=0.005)
    assert result == pytest.approx(expected, rel=1e-10)


def test_custom_gravity():
    m = mass_flow_for_froude(1.0, rhol=1000.0, D=0.01, g=1.62)
    # Fr = 1 at g = 1.62, so the result matches the unit Froude case: 0.804331
    expected = 1 / (1 + (1 + 2 * (10 / 11)**3.5) * 0.1)
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=m, D=0.01, g=1.62)
    assert result == pytest.approx(expected, rel=1e-10)


def test_default_gravity_is_standard_gravity():
    default = Xu_Fang_voidage(0.3, 900.0, 20.0, m=0.05, D=0.01)
    explicit = Xu_Fang_voidage(0.3, 900.0, 20.0, m=0.05, D=0.01, g=9.80665)
    assert default == pytest.approx(explicit, rel=1e-12)


def test_documented_example():
    # (1-x)/x * rhog/rhol = 1.5*0.003125 = 0.0046875; alpha_h = 0.995334
    # G = 1/(pi*0.09/4) = 14.14711; Fr = G^2/(9.80665*0.3*800^2) = 1.06295e-4
    # Fr^-0.2 = 6.23300; alpha_h^3.5 = 0.983765
    # alpha = 1/(1 + (1 + 2*6.23300*0.983765)*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800., 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-10)


@pytest.mark.parametrize("x, rhol, rhog, m, D", [
    (0.05, 1200.0, 30.0, 0.01, 0.004),
    (0.50, 1000.0, 50.0, 0.20, 0.020),
    (0.95, 600.0, 80.0, 0.03, 0.001),
])
def test_general_inputs_follow_equation(x, rhol, rhog, m, D):
    # Direct evaluation of the documented equation with the definitions above
    ratio = (1 - x) / x * rhog / rhol
    alpha_h = 1 / (1 + ratio)
    G = m / (np.pi * D**2 / 4)
    Fr = G**2 / (9.80665 * D * rhol**2)
    expected = 1 / (1 + (1 + 2 * Fr**-0.2 * alpha_h**3.5) * ratio)
    result = Xu_Fang_voidage(x, rhol, rhog, m=m, D=D)
    assert result == pytest.approx(expected, rel=1e-10)


def test_all_vapor():
    # x = 1 gives (1-x)/x = 0, so alpha = 1/(1 + 0) = 1
    assert Xu_Fang_voidage(1.0, 1000.0, 50.0, m=0.1, D=0.01) == pytest.approx(1.0, rel=1e-12)


def test_below_homogeneous_void_fraction():
    # The multiplier on (1-x)/x*rhog/rhol exceeds 1, so 0 < alpha < alpha_h
    # alpha_h = 1/(1 + 1*0.1) = 10/11
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=0.1, D=0.01)
    assert 0 < result < 10 / 11


# LOOKS WRONG: the example (m=1, D=0.3, rhol=800) is presented as normal use, I would expect inputs inside the claimed range, because its Fr_lo is about 1.06e-4, far below the stated minimum of 0.02.
# LOOKS WRONG: the example uses rhog=2.5 and rhol=800, I would expect a density ratio of at least 0.004, because rhog/rhol = 0.003125 is below the stated 0.004-0.153 range.
