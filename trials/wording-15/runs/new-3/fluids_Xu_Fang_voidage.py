import numpy as np
import pytest

from fluids.two_phase_voidage import Xu_Fang_voidage

G0 = 9.80665  # standard gravity, m/s^2


def expected_alpha(x, rhol, rhog, m, D, g=G0):
    # G = m/(pi D^2/4); Fr_lo = G^2/(g D rhol^2)
    # alpha_h = 1/(1 + (1-x)/x * rhog/rhol)  (homogeneous void fraction)
    G = m / (np.pi * D**2 / 4)
    Fr = G**2 / (g * D * rhol**2)
    ratio = (1 - x) / x * rhog / rhol
    alpha_h = 1 / (1 + ratio)
    return 1 / (1 + (1 + 2 * Fr**-0.2 * alpha_h**3.5) * ratio)


def mass_flow_for_froude(Fr, rhol, D, g=G0):
    # Fr = G^2/(g D rhol^2) -> G = rhol*sqrt(Fr g D); m = G pi D^2/4
    return rhol * np.sqrt(Fr * g * D) * np.pi * D**2 / 4


def test_documented_example():
    # G = 1/(pi*0.0225) = 14.1471; Fr = 14.1471^2/(9.80665*0.3*800^2) = 1.06295e-4
    # ratio = 1.5*2.5/800 = 0.0046875; alpha_h = 0.995334
    # 1 + 2*6.2330*0.983765 = 13.2636; alpha = 1/(1 + 13.2636*0.0046875) = 0.941466
    result = Xu_Fang_voidage(0.4, 800.0, 2.5, m=1, D=0.3)
    assert result == pytest.approx(0.9414660089942093, rel=1e-10)


def test_unit_froude_number():
    m = mass_flow_for_froude(1.0, 1000.0, 0.01)
    # ratio = 1*10/1000 = 0.01; alpha_h = 1/1.01; alpha_h^3.5 = 0.9657733
    # alpha = 1/(1 + (1 + 2*0.9657733)*0.01) = 1/1.0293155 = 0.9715195
    result = Xu_Fang_voidage(0.5, 1000.0, 10.0, m=m, D=0.01)
    assert result == pytest.approx(0.9715195, rel=1e-6)


def test_froude_32_low_quality():
    m = mass_flow_for_froude(32.0, 1000.0, 0.005)
    # Fr^-0.2 = 32^-0.2 = 0.5; ratio = 9*0.1 = 0.9; alpha_h = 1/1.9
    # alpha_h^3.5 = 0.105770; alpha = 1/(1 + (1 + 0.105770)*0.9) = 0.501205
    result = Xu_Fang_voidage(0.1, 1000.0, 100.0, m=m, D=0.005)
    assert result == pytest.approx(0.501205, rel=1e-5)


@pytest.mark.parametrize(
    "x, rhol, rhog, m, D",
    [
        # each expected value is the documented equation, evaluated by expected_alpha
        (0.01, 1200.0, 30.0, 0.02, 0.008),
        (0.25, 1100.0, 60.0, 0.01, 0.004),
        (0.60, 950.0, 45.0, 0.05, 0.010),
        (0.90, 600.0, 80.0, 0.003, 0.002),
        (0.99, 1300.0, 6.0, 0.10, 0.020),
    ],
)
def test_matches_documented_equation(x, rhol, rhog, m, D):
    result = Xu_Fang_voidage(x, rhol, rhog, m=m, D=D)
    assert result == pytest.approx(expected_alpha(x, rhol, rhog, m, D), rel=1e-10)


def test_custom_gravity():
    # g enters only through Fr = G^2/(g D rhol^2)
    args = (0.3, 1000.0, 20.0)
    result = Xu_Fang_voidage(*args, m=0.02, D=0.008, g=1.62)
    assert result == pytest.approx(expected_alpha(*args, 0.02, 0.008, g=1.62), rel=1e-10)


def test_default_gravity_is_standard():
    default = Xu_Fang_voidage(0.3, 1000.0, 20.0, m=0.02, D=0.008)
    explicit = Xu_Fang_voidage(0.3, 1000.0, 20.0, m=0.02, D=0.008, g=G0)
    assert default == pytest.approx(explicit, rel=1e-6)


def test_all_vapor():
    # x = 1 -> (1-x)/x = 0 -> alpha = 1/(1 + 0) = 1
    assert Xu_Fang_voidage(1.0, 1000.0, 20.0, m=0.02, D=0.008) == pytest.approx(1.0, rel=1e-12)


def test_below_homogeneous_void_fraction():
    # the factor (1 + 2 Fr^-0.2 alpha_h^3.5) > 1, so alpha < alpha_h
    # alpha_h = 1/(1 + (0.7/0.3)*(20/1000)) = 1/1.0466667 = 0.955414
    result = Xu_Fang_voidage(0.3, 1000.0, 20.0, m=0.02, D=0.008)
    assert 0 < result < 0.955414


# LOOKS WRONG: the example uses x=0.4, rhol=800, rhog=2.5, m=1, D=0.3, but I would expect inputs within the stated ranges, because it gives Frlo of about 1.1e-4 (minimum 0.02) and rhog/rhol of 0.0031 (minimum 0.004).

# WORDING: alpha_h and Fr_lo are not defined in the docstring; define alpha_h as the homogeneous void fraction and Fr_lo as G^2/(g D rho_l^2).
