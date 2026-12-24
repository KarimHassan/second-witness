import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665

# Fluid from the documented example
FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)
ANGLES = {"general": 35.0, "water": 45.0, "hydrocarbon": 35.0,
          "cryogenic": 1.0, "refrigerant": 35.0}
CORRELATIONS = list(ANGLES)


def expected_h(correlation, q, angle=None, fluid=FLUID, wall=WALL):
    rhol, rhog = fluid["rhol"], fluid["rhog"]
    mul, kl, Cpl = fluid["mul"], fluid["kl"], fluid["Cpl"]
    Hvap, sigma, Tsat = fluid["Hvap"], fluid["sigma"], fluid["Tsat"]
    theta = ANGLES[correlation] if angle is None else angle
    d = 0.0146*theta*np.sqrt(2*sigma/(G*(rhol - rhog)))
    alpha = kl/(rhol*Cpl)
    X1 = q*d/(kl*Tsat)
    X2 = alpha**2*rhol/(sigma*d)
    X3 = Cpl*Tsat*d**2/alpha**2
    X4 = Hvap*d**2/alpha**2
    X5 = rhog/rhol
    X6 = Cpl*mul/kl
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(rhol*Cpl*kl)
    X8 = (rhol - rhog)/rhol
    if correlation == "general":
        # X4 (not X3) takes the 0.371 exponent: this form reproduces the
        # documented example and agrees with the cited correlation
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*kl/d


def test_documented_example():
    # d = 0.0146*35*sqrt(2*0.0082/(9.80665*548.91)) = 8.9193e-4 m
    # alpha = 0.086/(567*2730) = 5.5559e-8 m^2/s
    # ln X2 = -15.2455, ln X4 = 31.8810, ln X5 = -3.4450, ln X8 = -0.03243
    # h = A*q^0.674 and q = h*Te, so h = (A*16.2^0.674)^(1/0.326)
    # ln A = 1.4459; ln h = (1.4459 + 0.674*2.7850)/0.326 = 10.193
    # h = 26722 W/m^2/K
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-3)


@pytest.mark.parametrize("correlation", CORRELATIONS)
@pytest.mark.parametrize("q", [1e4, 2e5])
def test_heat_flux_form_with_default_angle(correlation, q):
    # h = Nu(X groups)*kl/d, documented equation for each correlation,
    # theta = 45 (water), 1 (cryogenic), 35 (others), as in expected_h
    h = Stephan_Abdelsalam(q=q, correlation=correlation, **WALL, **FLUID)
    assert h == pytest.approx(expected_h(correlation, q), rel=1e-3)


@pytest.mark.parametrize("correlation", CORRELATIONS)
def test_explicit_angle_overrides_automatic_angle(correlation):
    # same equations with d = 0.0146*20*sqrt(2*sigma/(g*(rhol-rhog)))
    h = Stephan_Abdelsalam(q=5e4, angle=20.0, correlation=correlation,
                           **WALL, **FLUID)
    assert h == pytest.approx(expected_h(correlation, 5e4, angle=20.0), rel=1e-3)


def test_default_correlation_is_general():
    # omitted correlation: 0.23*X1^0.674*X2^0.35*X4^0.371*X5^0.297*X8^-1.73*kl/d
    h = Stephan_Abdelsalam(q=5e4, **FLUID)
    assert h == pytest.approx(expected_h("general", 5e4), rel=1e-3)


@pytest.mark.parametrize("correlation", CORRELATIONS)
def test_excess_temperature_form_is_consistent_with_heat_flux_form(correlation):
    # q = h*Te, so evaluating the equation at q = h*16.2 must return h
    h = Stephan_Abdelsalam(Te=16.2, correlation=correlation, **WALL, **FLUID)
    assert h == pytest.approx(expected_h(correlation, h*16.2), rel=1e-3)


def test_cryogenic_wall_properties_are_used():
    # only X7 changes, with exponent 0.117:
    # ratio = ((2700*900*237)/(8960*384*401))^0.117
    base = Stephan_Abdelsalam(q=5e4, correlation="cryogenic", **WALL, **FLUID)
    other = Stephan_Abdelsalam(q=5e4, correlation="cryogenic", kw=237.0,
                               rhow=2700.0, Cpw=900.0, **FLUID)
    ratio = ((2700.0*900.0*237.0)/(8960.0*384.0*401.0))**0.117
    assert other/base == pytest.approx(ratio, rel=1e-9)


@pytest.mark.parametrize("correlation",
                         ["general", "water", "hydrocarbon", "refrigerant"])
def test_wall_properties_ignored_outside_cryogenic(correlation):
    # X7 appears only in the cryogenic equation, so the ratio is 1
    base = Stephan_Abdelsalam(q=5e4, correlation=correlation, **FLUID)
    other = Stephan_Abdelsalam(q=5e4, correlation=correlation, kw=237.0,
                               rhow=2700.0, Cpw=900.0, **FLUID)
    assert other == pytest.approx(base, rel=1e-12)


def test_missing_heat_flux_and_excess_temperature_raises():
    # "Either heat flux or excess temperature is required"
    with pytest.raises(Exception):
        Stephan_Abdelsalam(**FLUID)


def test_unknown_correlation_raises():
    # only the five listed names are accepted
    with pytest.raises(Exception):
        Stephan_Abdelsalam(q=5e4, correlation="not_a_correlation", **FLUID)


# LOOKS WRONG: the general equation uses X3^0.371 (Cp*Tsat), I would expect X4^0.371 (Hvap), because X4 reproduces the 26722 example (X3 gives about 1.44e5) and matches the Stephan-Abdelsalam general correlation.
# LOOKS WRONG: rhow defaults to 8.96 kg/m^3, I would expect 8960 kg/m^3, because the stated copper density 8.96 is in g/cm^3.
# LOOKS WRONG: Tsat is documented in [Pa], I would expect [K], because it is a saturation temperature.

# NOT SETTLED: supplying both Te and q is allowed by the signature, so which one should take precedence, or should the call be rejected?
