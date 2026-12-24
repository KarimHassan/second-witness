import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2

# Fluid from the documented example
FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)  # copper, SI units

CORRELATIONS = ["general", "water", "hydrocarbon", "cryogenic", "refrigerant"]


def expected_h(correlation, q, angle, p=FLUID, wall=WALL):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    Db = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(p["rhol"] - p["rhog"])))
    alpha = p["kl"]/(p["rhol"]*p["Cpl"])
    X1 = q*Db/(p["kl"]*p["Tsat"])
    X2 = alpha**2*p["rhol"]/(p["sigma"]*Db)
    X3 = p["Cpl"]*p["Tsat"]*Db**2/alpha**2
    X4 = p["Hvap"]*Db**2/alpha**2
    X5 = p["rhog"]/p["rhol"]
    X6 = p["Cpl"]*p["mul"]/p["kl"]
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(p["rhol"]*p["Cpl"]*p["kl"])
    X8 = (p["rhol"] - p["rhog"])/p["rhol"]

    if correlation == "general":
        # X4 (not the printed X3) carries the 0.371 exponent: only this
        # reproduces the documented example, 26722.44 W/m^2/K
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*p["kl"]/Db


def test_documented_example():
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    # value printed in the documentation, attributed to Serth
    assert h == pytest.approx(26722.441071108373, rel=1e-9)


@pytest.mark.parametrize("correlation", CORRELATIONS)
@pytest.mark.parametrize("q", [1e3, 2e4, 3e5])
def test_heat_flux_form(correlation, q):
    h = Stephan_Abdelsalam(q=q, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    # h = Nu(X groups)*kl/Db, arithmetic in expected_h
    assert h == pytest.approx(expected_h(correlation, q, 35), rel=1e-9)


@pytest.mark.parametrize("correlation,n", [
    ("general", 0.674),
    ("water", 0.673),
    ("hydrocarbon", 0.67),
    ("cryogenic", 0.624),
    ("refrigerant", 0.745),
])
def test_excess_temperature_form(correlation, n):
    Te = 12.0
    h = Stephan_Abdelsalam(Te=Te, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    # h = A*q**n and q = h*Te, so h = (A*Te**n)**(1/(1-n)); A = h at q = 1
    A = expected_h(correlation, 1.0, 35)
    assert h == pytest.approx((A*Te**n)**(1/(1 - n)), rel=1e-9)


@pytest.mark.parametrize("correlation,angle", [
    ("water", 45),
    ("hydrocarbon", 35),
    ("cryogenic", 1),
    ("refrigerant", 35),
])
def test_default_contact_angle(correlation, angle):
    h = Stephan_Abdelsalam(q=2e4, correlation=correlation, **FLUID, **WALL)
    # contact angles of Stephan and Abdelsalam: water 45, hydrocarbons and
    # refrigerants 35, cryogenic fluids 1 degree
    assert h == pytest.approx(expected_h(correlation, 2e4, angle), rel=1e-9)


def test_explicit_angle_overrides_automatic_angle():
    h = Stephan_Abdelsalam(q=2e4, angle=60, correlation="water", **FLUID)
    # Db evaluated with theta = 60 instead of 45
    assert h == pytest.approx(expected_h("water", 2e4, 60), rel=1e-9)


def test_default_wall_is_copper():
    h = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", **FLUID)
    # copper: kw = 401 W/m/K, rhow = 8960 kg/m^3, Cpw = 384 J/kg/K, angle = 1
    assert h == pytest.approx(expected_h("cryogenic", 2e4, 1), rel=1e-9)

# LOOKS WRONG: the general correlation is printed with X3^0.371, I would expect X4^0.371, because only X4 (latent heat) reproduces the documented example of 26722.44, while X3 gives a value several times larger.
# LOOKS WRONG: the default rhow is 8.96 and described as copper in kg/m^3, I would expect 8960, because 8.96 is copper's density in g/cm^3.
# LOOKS WRONG: Tsat is documented in [Pa], I would expect [K], because it is a saturation temperature.
# LOOKS WRONG: an unknown correlation is said to raise IndexError from a dictionary lookup, I would expect KeyError, because that is what a missing dictionary key raises.
# NOT SETTLED: the documentation gives no automatic contact angle for 'general', so what angle should be used when correlation='general' and angle is omitted?
