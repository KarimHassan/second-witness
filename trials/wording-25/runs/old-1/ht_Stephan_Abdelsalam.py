import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2
REL = 1e-3   # loose enough to accept g = 9.81

WATER = dict(rhol=957.854, rhog=0.595593, mul=2.79e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)

NITROGEN = dict(rhol=806.1, rhog=4.61, mul=1.58e-4, kl=0.1396, Cpl=2040.0,
                Hvap=1.99e5, sigma=0.00885, Tsat=77.35)

WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)

# Heat flux exponent (exponent of X1) in each documented correlation
EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
             "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(correlation, p, q, angle, kw=401.0, rhow=8960.0, Cpw=384.0):
    rhol, rhog, kl, Cpl = p["rhol"], p["rhog"], p["kl"], p["Cpl"]
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    db = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(rhol - rhog)))
    alpha = kl/(rhol*Cpl)  # thermal diffusivity
    X1 = q*db/(kl*p["Tsat"])
    X2 = alpha**2*rhol/(p["sigma"]*db)
    X3 = Cpl*p["Tsat"]*db**2/alpha**2
    X4 = p["Hvap"]*db**2/alpha**2
    X5 = rhog/rhol
    X6 = Cpl*p["mul"]/kl
    X7 = rhow*Cpw*kw/(rhol*Cpl*kl)
    X8 = (rhol - rhog)/rhol

    if correlation == "general":
        # X4 (latent heat group) carries the 0.371 exponent. The documented
        # example gives 26722 W/m^2/K with X4, about 144000 with X3.
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*kl/db


def test_documented_example():
    # Db = 0.0146*35*sqrt(2*0.0082/(9.80665*548.91)) = 8.919e-4 m
    # Solving h = C*(h*16.2)**0.674 with the general correlation gives
    # h = 2.672e4 W/m^2/K, matching the documented 26722.44
    h = Stephan_Abdelsalam(Te=16.2, Tsat=437.5, Cpl=2730., kl=0.086,
                           mul=156E-6, sigma=0.0082, Hvap=272E3, rhol=567,
                           rhog=18.09, angle=35)
    assert h == pytest.approx(26722.441071108373, rel=REL)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
@pytest.mark.parametrize("q", [1e4, 1e5])
def test_correlation_with_heat_flux(correlation, q):
    p = NITROGEN if correlation == "cryogenic" else WATER
    # expected = Nu(documented correlation)*kl/Db, arithmetic in expected_h
    expected = expected_h(correlation, p, q, angle=40.0)
    h = Stephan_Abdelsalam(q=q, angle=40.0, correlation=correlation,
                           **p, **WALL)
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_correlation_with_excess_temperature(correlation):
    p = NITROGEN if correlation == "cryogenic" else WATER
    Te = 5.0
    n = EXPONENTS[correlation]
    # h = h1*q**n, where h1 = h at q = 1, and q = h*Te
    # so h = (h1*Te**n)**(1/(1 - n))
    h1 = expected_h(correlation, p, 1.0, angle=40.0)
    expected = (h1*Te**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=Te, angle=40.0, correlation=correlation,
                           **p, **WALL)
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("correlation, angle", [
    ("water", 45.0),
    ("hydrocarbon", 35.0),
    ("cryogenic", 1.0),
    ("refrigerant", 35.0),
])
def test_contact_angle_from_paper_selected_automatically(correlation, angle):
    # Contact angles of Stephan and Abdelsalam (1980): water 45 deg,
    # hydrocarbons 35 deg, cryogenic fluids 1 deg, refrigerants 35 deg
    p = NITROGEN if correlation == "cryogenic" else WATER
    expected = expected_h(correlation, p, 5e4, angle=angle)
    h = Stephan_Abdelsalam(q=5e4, correlation=correlation, **p, **WALL)
    assert h == pytest.approx(expected, rel=REL)


def test_default_correlation_is_general():
    # No correlation argument: 0.23*X1^0.674*X2^0.35*X4^0.371*X5^0.297*X8^-1.73*kl/Db
    expected = expected_h("general", WATER, 5e4, angle=50.0)
    h = Stephan_Abdelsalam(q=5e4, angle=50.0, **WATER)
    assert h == pytest.approx(expected, rel=REL)


# LOOKS WRONG: the general correlation uses X3^0.371, I would expect X4^0.371 (X4 = Hvap*Db^2/alpha^2), because only X4 reproduces the documented example of 26722 (X3 gives about 144000).
# LOOKS WRONG: rhow defaults to 8.96 with unit kg/m^3, I would expect 8960, because the text says the defaults are copper properties and 8.96 is copper's density in g/cm^3.
# LOOKS WRONG: Tsat is documented in [Pa], I would expect [K], because it is a saturation temperature and X1 and X3 need kelvin.
# LOOKS WRONG: an unknown correlation is said to raise IndexError from a dictionary lookup, I would expect KeyError, because that is what a missing dictionary key raises.
# NOT SETTLED: the contact angle for the 'general' correlation when angle is omitted is not stated; which value in degrees should be used?
