import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

# Saturated water near 1 atm (representative values)
WATER = dict(rhol=958.0, rhog=0.597, mul=2.82e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)
# Saturated nitrogen near 1 atm (representative values)
NITROGEN = dict(rhol=807.0, rhog=4.6, mul=1.6e-4, kl=0.14, Cpl=2040.0,
                Hvap=1.99e5, sigma=0.0089, Tsat=77.35)
# Wall properties of copper in SI units
COPPER = dict(kw=401.0, rhow=8960.0, Cpw=384.0)

NAMES = ["general", "water", "hydrocarbon", "cryogenic", "refrigerant"]
# Contact angles of Stephan and Abdelsalam, degrees: water 45, cryogenic 1, others 35
ANGLES = {"general": 35.0, "water": 45.0, "hydrocarbon": 35.0,
          "cryogenic": 1.0, "refrigerant": 35.0}
# Exponent on X1, and therefore on q, in each documented equation
Q_EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
               "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(name, p, q, angle, wall=COPPER):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    d = 0.0146 * angle * np.sqrt(2 * p["sigma"] / (9.80665 * (p["rhol"] - p["rhog"])))
    # alpha = kl/(rhol*Cpl), the thermal diffusivity of the liquid
    a = p["kl"] / (p["rhol"] * p["Cpl"])
    X1 = q * d / (p["kl"] * p["Tsat"])
    X2 = a**2 * p["rhol"] / (p["sigma"] * d)
    X3 = p["Cpl"] * p["Tsat"] * d**2 / a**2
    X4 = p["Hvap"] * d**2 / a**2
    X5 = p["rhog"] / p["rhol"]
    X6 = p["Cpl"] * p["mul"] / p["kl"]
    X7 = wall["rhow"] * wall["Cpw"] * wall["kw"] / (p["rhol"] * p["Cpl"] * p["kl"])
    X8 = (p["rhol"] - p["rhog"]) / p["rhol"]
    if name == "general":
        Nu = 0.23 * X1**0.674 * X2**0.35 * X3**0.371 * X5**0.297 * X8**-1.73
    elif name == "water":
        Nu = 0.246e7 * X1**0.673 * X4**-1.58 * X3**1.26 * X8**5.22
    elif name == "hydrocarbon":
        Nu = 0.0546 * X5**0.335 * X1**0.67 * X8**-4.33 * X4**0.248
    elif name == "cryogenic":
        Nu = 4.82 * X1**0.624 * X7**0.117 * X3**0.374 * X4**-0.329 * X5**0.257
    else:
        Nu = 207 * X1**0.745 * X5**0.581 * X6**0.533
    return Nu * p["kl"] / d


def fluid_for(name):
    return NITROGEN if name == "cryogenic" else WATER


@pytest.mark.parametrize("name", NAMES)
def test_heat_flux_form_with_explicit_angle(name):
    p = fluid_for(name)
    result = Stephan_Abdelsalam(q=5e4, angle=50.0, correlation=name, **p, **COPPER)
    # h = Nu(X1..X8)*kl/Db at q = 5e4 W/m^2, theta = 50 deg (see expected_h)
    expected = expected_h(name, p, 5e4, 50.0)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_automatic_contact_angle(name):
    p = fluid_for(name)
    result = Stephan_Abdelsalam(q=2e4, correlation=name, **p, **COPPER)
    # h = Nu*kl/Db at q = 2e4 W/m^2 with theta = ANGLES[name]
    expected = expected_h(name, p, 2e4, ANGLES[name])
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_excess_temperature_form(name):
    p = fluid_for(name)
    Te = 8.0
    result = Stephan_Abdelsalam(Te=Te, correlation=name, **p, **COPPER)
    # h = C*q**n and q = h*Te, so h = (C*Te**n)**(1/(1 - n)), C = h at q = 1
    n = Q_EXPONENTS[name]
    C = expected_h(name, p, 1.0, ANGLES[name])
    expected = (C * Te**n) ** (1 / (1 - n))
    assert result == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("name", NAMES)
def test_excess_temperature_and_heat_flux_are_consistent(name):
    p = fluid_for(name)
    h_Te = Stephan_Abdelsalam(Te=10.0, correlation=name, **p, **COPPER)
    # By definition q = h*Te = h_Te*10
    h_q = Stephan_Abdelsalam(q=h_Te * 10.0, correlation=name, **p, **COPPER)
    assert h_q == pytest.approx(h_Te, rel=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_heat_flux_exponent(name):
    p = fluid_for(name)
    h1 = Stephan_Abdelsalam(q=1e4, correlation=name, **p, **COPPER)
    h2 = Stephan_Abdelsalam(q=8e4, correlation=name, **p, **COPPER)
    # h2/h1 = (8e4/1e4)**n = 8**n
    assert h2 / h1 == pytest.approx(8.0 ** Q_EXPONENTS[name], rel=1e-9)


def test_default_correlation_is_general():
    result = Stephan_Abdelsalam(q=3e4, **WATER)
    # General equation, theta = 35 deg
    expected = expected_h("general", WATER, 3e4, 35.0)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("wall", [
    dict(kw=16.0, rhow=8000.0, Cpw=500.0),
    dict(kw=237.0, rhow=2700.0, Cpw=900.0),
])
def test_cryogenic_wall_properties(wall):
    result = Stephan_Abdelsalam(q=1e4, correlation="cryogenic", **NITROGEN, **wall)
    # Cryogenic equation with X7 = rhow*Cpw*kw/(rhol*Cpl*kl), theta = 1 deg
    expected = expected_h("cryogenic", NITROGEN, 1e4, 1.0, wall)
    assert result == pytest.approx(expected, rel=1e-3)


def test_documented_example():
    result = Stephan_Abdelsalam(Te=16.2, Tsat=437.5, Cpl=2730.0, kl=0.086,
                                mul=156e-6, sigma=0.0082, Hvap=272e3,
                                rhol=567.0, rhog=18.09, angle=35)
    # Value printed in the docstring example
    assert result == pytest.approx(26722.441071108373, rel=1e-6)

# LOOKS WRONG: rhow defaults to 8.96 [kg/m^3], expected 8960 kg/m^3, because the Notes say the defaults are copper and 8.96 is its density in g/cm^3.
# LOOKS WRONG: Tsat is given in [Pa], expected [K], because it is a saturation temperature and the X1 and X3 groups need a temperature.
# LOOKS WRONG: the bubble diameter is written D_d, d_B and D_b, expected one symbol, because only D_b is defined although all three appear to mean the departure diameter.
# LOOKS WRONG: alpha appears in X2, X3 and X4 without a definition, expected alpha = k_L/(rho_L C_{p,L}), because the groups cannot be evaluated without it.
# LOOKS WRONG: the contact angle is said to be selected automatically but no values are given, expected 45 degrees for water, 1 for cryogenics and 35 otherwise to be stated, because h depends on them.

# NOT SETTLED: When both Te and q are supplied, which one should determine h, or should the call be rejected?
