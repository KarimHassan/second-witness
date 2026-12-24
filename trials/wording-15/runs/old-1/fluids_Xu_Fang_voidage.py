import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage

# Definitions used:
#   G       = m / (pi/4 * D^2)                  mass flux
#   Fr_lo   = G^2 / (g * D * rhol^2)            liquid-only Froude number
#   alpha_h = 1 / (1 + (1-x)/x * rhog/rhol)     homogeneous void fraction
#   alpha   = 1 / (1 + (1 + 2*Fr_lo^-0.2*alpha_h^3.5) * (1-x)/x * rhog/rhol)
#
# With g=10 and D=0.1, g*D = 1, so Fr_lo = (G/rhol)^2.
# With rhol=1000, m = Fr_lo^0.5 * 1000 * pi * 0.01/4 = 2.5*pi*Fr_lo^0.5.


def mass_flow_for_froude(Fr):
    return 2.5 * np.pi * np.sqrt(Fr)


def test_docstring_example():
    # G = 1/(pi/4*0.09) = 14.1471
    # Fr_lo = 14.1471^2/(9.80665*0.3*800^2) = 1.06295e-4; Fr_lo^-0.2 = 6.2331
    # (1-x)/x*rhog/rhol = 1.5*0.003125 = 0.0046875
    # alpha_h = 1/1.0046875 = 0.995334; alpha_h^3.5 = 0.983765
    # alpha = 1/(1 + (1 + 2*6.2331*0.983765)*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800.0, 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-9)


def test_unit_froude_number():
    # Fr_lo = 1; (1-x)/x*rhog/rhol = 1*0.1 = 0.1
    # alpha_h = 1/1.1; alpha_h^3.5 = 0.716351
    # alpha = 1/(1 + (1 + 2*1*0.716351)*0.1) = 1/1.2432702 = 0.804330
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=mass_flow_for_froude(1.0), D=0.1, g=10.0)
    assert result == pytest.approx(0.804330, rel=1e-5)


def test_high_froude_number():
    # Fr_lo = 32; Fr_lo^-0.2 = 0.5; alpha_h^3.5 = 0.716351
    # alpha = 1/(1 + (1 + 2*0.5*0.716351)*0.1) = 1/1.1716351 = 0.853508
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=mass_flow_for_froude(32.0), D=0.1, g=10.0)
    assert result == pytest.approx(0.853508, rel=1e-5)


def test_low_froude_number():
    # Fr_lo = 1/32; Fr_lo^-0.2 = 2; alpha_h^3.5 = 0.716351
    # alpha = 1/(1 + (1 + 2*2*0.716351)*0.1) = 1/1.3865404 = 0.721220
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=mass_flow_for_froude(1.0 / 32.0), D=0.1, g=10.0)
    assert result == pytest.approx(0.721220, rel=1e-5)


def test_low_quality():
    # Fr_lo = 1; (1-x)/x*rhog/rhol = 4*0.1 = 0.4
    # alpha_h = 1/1.4; alpha_h^3.5 = 0.308001
    # alpha = 1/(1 + (1 + 2*0.308001)*0.4) = 1/1.646401 = 0.607385
    result = Xu_Fang_voidage(0.2, 1000.0, 100.0, m=mass_flow_for_froude(1.0), D=0.1, g=10.0)
    assert result == pytest.approx(0.607385, rel=1e-5)


def test_default_gravity_is_standard_gravity():
    # The default g is standard gravity, 9.80665 m/s^2
    default = Xu_Fang_voidage(0.3, 900.0, 20.0, m=0.5, D=0.05)
    explicit = Xu_Fang_voidage(0.3, 900.0, 20.0, m=0.5, D=0.05, g=9.80665)
    assert default == pytest.approx(explicit, rel=1e-12)


def test_gravity_argument_is_used():
    # g = 10*32 = 320 with G = rhol gives Fr_lo = 1/(320*0.1) = 1/32
    # This is the low Froude number case: alpha = 0.721220
    result = Xu_Fang_voidage(0.5, 1000.0, 100.0, m=mass_flow_for_froude(1.0), D=0.1, g=320.0)
    assert result == pytest.approx(0.721220, rel=1e-5)


def test_all_vapor():
    # x = 1: (1-x)/x = 0, so alpha = 1/(1 + 0) = 1
    result = Xu_Fang_voidage(1.0, 1000.0, 100.0, m=1.0, D=0.1)
    assert result == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("x", [0.01, 0.1, 0.5, 0.9, 0.99])
def test_below_homogeneous_void_fraction(x):
    # The factor (1 + 2*Fr_lo^-0.2*alpha_h^3.5) exceeds 1, so 0 < alpha < alpha_h
    alpha_h = 1.0 / (1.0 + (1.0 - x) / x * 30.0 / 1100.0)
    result = Xu_Fang_voidage(x, 1100.0, 30.0, m=0.1, D=0.01)
    assert 0.0 < result < alpha_h

# LOOKS WRONG: the example is presented as a normal use, but it gives Fr_lo of about 1.06e-4 and rhog/rhol of 0.003125, and I would expect it to lie within the stated ranges (0.02 to 145 and 0.004 to 0.153) because both values fall below them.
# LOOKS WRONG: suitability is claimed for x from 0 to 1, but I would expect x = 0 to be excluded or defined as the limit alpha = 0, because the documented equation divides by x.
