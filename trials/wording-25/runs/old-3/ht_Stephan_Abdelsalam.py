import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665

FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)

WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)

EXPONENT_Q = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
              "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(correlation, q, angle):
    rhol, rhog = FLUID["rhol"], FLUID["rhog"]
    mul, kl, Cpl = FLUID["mul"], FLUID["kl"], FLUID["Cpl"]
    Hvap, sigma, Tsat = FLUID["Hvap"], FLUID["sigma"], FLUID["Tsat"]

    # Db = 0.0146*theta[deg]*sqrt(2*sigma/(g*(rhol - rhog)))
    Db = 0.0146*angle*np.sqrt(2*sigma/(G*(rhol - rhog)))
    # alpha = kl/(rhol*Cpl), thermal diffusivity
    alpha = kl/(rhol*Cpl)

    X1 = q*Db/(kl*Tsat)
    X2 = alpha**2*rhol/(sigma*Db)
    X3 = Cpl*Tsat*Db**2/alpha**2
    X4 = Hvap*Db**2/alpha**2
    X5 = rhog/rhol
    X6 = Cpl*mul/kl
    X7 = WALL["rhow"]*WALL["Cpw"]*WALL["kw"]/(rhol*Cpl*kl)
    X8 = (rhol - rhog)/rhol

    if correlation == "general":
        # X4**0.371 (not X3**0.371): only this reproduces the documented example
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*kl/Db


def test_documented_example():
    # Documented value. By hand: Db = 8.919e-4 m; with X4**0.371,
    # h = (exp(1.4459)*16.2**0.674)**(1/0.326), about 2.672e4
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-3)


@pytest.mark.parametrize("correlation", list(EXPONENT_Q))
@pytest.mark.parametrize("q", [1e4, 2e5])
def test_heat_flux_form(correlation, q):
    # expected = Nu(X1..X8)*kl/Db, evaluated from the correlation at this q
    expected = expected_h(correlation, q, angle=40.0)
    h = Stephan_Abdelsalam(q=q, angle=40.0, correlation=correlation,
                           **WALL, **FLUID)
    assert h == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("correlation", list(EXPONENT_Q))
def test_excess_temperature_form(correlation):
    Te = 12.0
    n = EXPONENT_Q[correlation]
    # h = A*q**n and q = h*Te, so h = (A*Te**n)**(1/(1 - n)); A = h at q = 1
    A = expected_h(correlation, 1.0, angle=40.0)
    expected = (A*Te**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=Te, angle=40.0, correlation=correlation,
                           **WALL, **FLUID)
    assert h == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("correlation, angle", [
    ("water", 45.0),
    ("hydrocarbon", 35.0),
    ("cryogenic", 1.0),
    ("refrigerant", 35.0),
])
def test_default_contact_angle_from_paper(correlation, angle):
    # Stephan & Abdelsalam contact angles: water 45, hydrocarbon 35,
    # cryogenic 1, refrigerant 35 degrees
    expected = expected_h(correlation, 5e4, angle)
    h = Stephan_Abdelsalam(q=5e4, correlation=correlation, **WALL, **FLUID)
    assert h == pytest.approx(expected, rel=2e-3)


def test_default_wall_properties_are_copper():
    # copper: k = 401 W/m/K, rho = 8960 kg/m^3, Cp = 384 J/kg/K
    expected = expected_h("cryogenic", 5e4, angle=1.0)
    h = Stephan_Abdelsalam(q=5e4, angle=1.0, correlation="cryogenic", **FLUID)
    assert h == pytest.approx(expected, rel=2e-3)


def test_unknown_correlation_raises_index_error():
    with pytest.raises(IndexError):
        Stephan_Abdelsalam(q=5e4, correlation="not a correlation", **FLUID)


# LOOKS WRONG: the general correlation uses X3^0.371, I would expect X4^0.371 (Hvap, not Cpl*Tsat), because by hand X4 gives the example's 26722 W/m^2/K while X3 gives about 1.44e5.
# LOOKS WRONG: rhow defaults to 8.96 kg/m^3, I would expect 8960 kg/m^3, because 8.96 is the density of copper in g/cm^3 and the other inputs are SI.
# LOOKS WRONG: Tsat is given in [Pa], I would expect [K], because it is a saturation temperature and X1 and X3 need kelvin.
# LOOKS WRONG: an unknown correlation is said to raise IndexError from a dictionary lookup, I would expect KeyError, because that is what a missing dictionary key raises.

# NOT SETTLED: the default contact angle for correlation='general' is not stated (the example passes 35 explicitly), so which angle should apply when it is omitted?
