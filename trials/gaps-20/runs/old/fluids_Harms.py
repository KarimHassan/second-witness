import numpy as np
import pytest

from fluids.two_phase_voidage import Harms


def expected_harms(x, rhol, rhog, mul, mug, m, D):
    # G = m / (pi D^2 / 4)
    G = m / (np.pi * D**2 / 4.0)
    # Re_l = G (1 - x) D / mu_l
    Re = G * (1.0 - x) * D / mul
    # Standard turbulent-turbulent Lockhart-Martinelli parameter
    Xtt = ((1.0 - x) / x)**0.9 * (rhog / rhol)**0.5 * (mul / mug)**0.1
    bracket = 1.0 - (10.06 * Re**-0.875 * (1.74 + 0.104 * Re**0.5)**2
                     * (1.376 + 7.242 / Xtt**1.655)**-0.5)
    return bracket**2


CASES = [
    # G=14.1471, Re=2546.48, Xtt=0.127617
    # (1.376+7.242/Xtt^1.655)^-0.5=0.067430
    # 10.06*Re^-0.875*(1.74+0.104*sqrt(Re))^2=0.51419
    # alpha=(1-0.51419*0.067430)^2=0.93186
    ((0.4, 800.0, 2.5, 1e-3, 1e-5, 1.0, 0.3), 0.93186),
    # G=636.620, Re=15915.5, Xtt=0.209486
    # (1.376+7.242/Xtt^1.655)^-0.5=0.101215
    # 10.06*Re^-0.875*(1.74+0.104*sqrt(Re))^2=0.46780
    # alpha=(1-0.46780*0.101215)^2=0.90755
    ((0.5, 1200.0, 30.0, 2e-4, 1.2e-5, 0.05, 0.01), 0.90755),
    # G=254.648, Re=11459.2, Xtt=0.374388
    # (1.376+7.242/Xtt^1.655)^-0.5=0.161820
    # 10.06*Re^-0.875*(1.74+0.104*sqrt(Re))^2=0.46793
    # alpha=(1-0.46793*0.161820)^2=0.85429
    ((0.1, 998.0, 1.2, 1e-3, 1.8e-5, 0.5, 0.05), 0.85429),
]


@pytest.mark.parametrize("args, rounded", CASES)
def test_matches_hand_calculation(args, rounded):
    assert Harms(*args) == pytest.approx(rounded, abs=5e-5)


@pytest.mark.parametrize("args, rounded", CASES)
def test_matches_documented_equation(args, rounded):
    assert Harms(*args) == pytest.approx(expected_harms(*args), rel=1e-9)


def test_documented_example():
    # Docstring value; agrees with the hand calculation (about 0.93186)
    result = Harms(0.4, 800.0, 2.5, 1e-3, 1e-5, m=1.0, D=0.3)
    assert result == pytest.approx(0.931860032466, rel=1e-9)


@pytest.mark.parametrize("x", [0.05, 0.2, 0.5, 0.8, 0.95])
def test_quality_sweep(x):
    args = (x, 1100.0, 40.0, 1.8e-4, 1.3e-5, 0.1, 0.012)
    # alpha = bracket^2 from the documented equation at each quality
    assert Harms(*args) == pytest.approx(expected_harms(*args), rel=1e-9)


def test_void_fraction_increases_with_quality():
    values = np.array([Harms(x, 1100.0, 40.0, 1.8e-4, 1.3e-5, 0.1, 0.012)
                       for x in np.linspace(0.1, 0.9, 9)])
    assert np.all(np.diff(values) > 0)
    assert np.all((values > 0) & (values < 1))


def test_depends_on_flow_and_diameter_only_through_reynolds_number():
    # Re_l = 4 m (1-x) / (pi D mu_l), so doubling both m and D leaves Re_l unchanged
    base = Harms(0.3, 900.0, 20.0, 3e-4, 1.2e-5, m=0.2, D=0.02)
    scaled = Harms(0.3, 900.0, 20.0, 3e-4, 1.2e-5, m=0.4, D=0.04)
    assert scaled == pytest.approx(base, rel=1e-9)


# NOT SETTLED: The equation is attributed to Tandon et al. (1985), whose model I recall as a different piecewise correlation in Re_l; I would expect the source to be Harms et al. (2003), so which paper are the constants and the outer square to be checked against?
# NOT SETTLED: X_tt is not defined in the docstring and the tests assume ((1-x)/x)^0.9 (rho_g/rho_l)^0.5 (mu_l/mu_g)^0.1; is this the intended form, including when the liquid or gas is laminar?
# NOT SETTLED: At low Re_l with large X_tt the bracket can go negative and squaring turns it into a positive, spurious void fraction; should the function raise, clip to 0, or return the squared value?
# NOT SETTLED: At x = 0 the limit of the equation is generally not zero, and the x = 0 and x = 1 evaluations involve division by zero; what should the function return at these endpoints?
