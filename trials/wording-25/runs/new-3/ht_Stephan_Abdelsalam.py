import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

# Standard gravity. The tolerance also accommodates g = 9.81.
G = 9.80665
REL = 5e-4

WATER = dict(rhol=957.854, rhog=0.595593, mul=2.82e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)
HYDROCARBON = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
                   Hvap=272e3, sigma=0.0082, Tsat=437.5)
NITROGEN = dict(rhol=807.0, rhog=4.6, mul=1.6e-4, kl=0.14, Cpl=2040.0,
                Hvap=199e3, sigma=8.9e-3, Tsat=77.4)
R134A = dict(rhol=1295.0, rhog=14.4, mul=2.7e-4, kl=0.092, Cpl=1280.0,
             Hvap=217e3, sigma=0.0115, Tsat=247.0)

COPPER = dict(kw=401.0, rhow=8960.0, Cpw=384.0)


def expected_h(f, correlation, angle, q, wall=COPPER):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    D = 0.0146*angle*np.sqrt(2*f["sigma"]/(G*(f["rhol"] - f["rhog"])))
    # alpha = kl/(rhol*Cpl)
    a = f["kl"]/(f["rhol"]*f["Cpl"])
    X1 = q*D/(f["kl"]*f["Tsat"])
    X2 = a**2*f["rhol"]/(f["sigma"]*D)
    X3 = f["Cpl"]*f["Tsat"]*D**2/a**2
    X4 = f["Hvap"]*D**2/a**2
    X5 = f["rhog"]/f["rhol"]
    X6 = f["Cpl"]*f["mul"]/f["kl"]
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(f["rhol"]*f["Cpl"]*f["kl"])
    X8 = (f["rhol"] - f["rhog"])/f["rhol"]
    if correlation == "general":
        # The exponent 0.371 is applied to X4 (Hvap), not X3 as printed:
        # only X4 reproduces the documented example, 26722 W/m^2/K.
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    # h = Nu*kl/Db
    return Nu*f["kl"]/D


CASES = [
    (WATER, "water", 45.0, 0.673),
    (HYDROCARBON, "hydrocarbon", 35.0, 0.67),
    (NITROGEN, "cryogenic", 1.0, 0.624),
    (R134A, "refrigerant", 35.0, 0.745),
    (HYDROCARBON, "general", 35.0, 0.674),
]


def test_documented_example():
    # Documented value, attributed to Serth: 26722.441071108373
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **HYDROCARBON)
    assert h == pytest.approx(26722.441071108373, rel=REL)


@pytest.mark.parametrize("fluid,correlation,angle,n", CASES)
def test_heat_flux_form(fluid, correlation, angle, n):
    # h = C*X...*kl/Db with q = 5e4 W/m^2, per the equations in expected_h
    expected = expected_h(fluid, correlation, angle, 5e4)
    h = Stephan_Abdelsalam(q=5e4, angle=angle, correlation=correlation,
                           **COPPER, **fluid)
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("fluid,correlation,angle,n", CASES)
def test_excess_temperature_form(fluid, correlation, angle, n):
    # q = h*Te and h = h1*q**n, where h1 is h at q = 1,
    # so h = (h1*Te**n)**(1/(1 - n))
    h1 = expected_h(fluid, correlation, angle, 1.0)
    expected = (h1*10.0**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=10.0, angle=angle, correlation=correlation,
                           **COPPER, **fluid)
    assert h == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("fluid,correlation,angle,n", CASES)
def test_te_and_q_forms_are_consistent(fluid, correlation, angle, n):
    h_te = Stephan_Abdelsalam(Te=8.0, angle=angle, correlation=correlation,
                              **COPPER, **fluid)
    # q = h*Te = h_te*8
    h_q = Stephan_Abdelsalam(q=h_te*8.0, angle=angle, correlation=correlation,
                             **COPPER, **fluid)
    assert h_q == pytest.approx(h_te, rel=1e-8)


@pytest.mark.parametrize("fluid,correlation,angle", [
    (WATER, "water", 45.0),
    (HYDROCARBON, "hydrocarbon", 35.0),
    (NITROGEN, "cryogenic", 1.0),
    (R134A, "refrigerant", 35.0),
])
def test_automatic_contact_angle(fluid, correlation, angle):
    # Stephan and Abdelsalam contact angles: water 45, hydrocarbon 35,
    # cryogenic 1, refrigerant 35 degrees
    expected = expected_h(fluid, correlation, angle, 2e4)
    h = Stephan_Abdelsalam(q=2e4, correlation=correlation, **COPPER, **fluid)
    assert h == pytest.approx(expected, rel=REL)


def test_supplied_angle_overrides_automatic_angle():
    # theta = 60 replaces the water value of 45 in Db
    expected = expected_h(WATER, "water", 60.0, 5e4)
    h = Stephan_Abdelsalam(q=5e4, angle=60.0, correlation="water", **WATER)
    assert h == pytest.approx(expected, rel=REL)


def test_default_wall_properties_are_copper():
    # Copper: k = 401 W/m/K, rho = 8960 kg/m^3, Cp = 384 J/kg/K
    expected = expected_h(NITROGEN, "cryogenic", 1.0, 2e4, wall=COPPER)
    h = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", **NITROGEN)
    assert h == pytest.approx(expected, rel=REL)


def test_cryogenic_wall_property_dependence():
    base = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", kw=401.0,
                              rhow=8960.0, Cpw=384.0, **NITROGEN)
    doubled = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", kw=802.0,
                                 rhow=8960.0, Cpw=384.0, **NITROGEN)
    # X7 is proportional to kw, so the ratio is 2**0.117
    assert doubled/base == pytest.approx(2**0.117, rel=1e-8)


def test_unknown_correlation_raises_index_error():
    with pytest.raises(IndexError):
        Stephan_Abdelsalam(q=2e4, correlation="not_a_correlation", **WATER)


# LOOKS WRONG: the general equation uses X3^0.371, I would expect X4^0.371, because only X4 (Hvap) reproduces the documented example of 26722 W/m^2/K, while X3 gives about 46300.
# LOOKS WRONG: rhow defaults to 8.96 kg/m^3, I would expect 8960 kg/m^3, because the stated copper density of 8.96 is in g/cm^3.
# LOOKS WRONG: Tsat is given in [Pa], I would expect [K], because it is a saturation temperature.
# LOOKS WRONG: the bubble diameter is written as D_d in X1 to X4, d_B in the h equations and D_b in its definition, I would expect one symbol, because all three appear to be the same quantity.

# NOT SETTLED: the automatic contact angle for the 'general' correlation is not stated, so which angle should apply when correlation='general' and angle is omitted?

# WORDING: "a evaporator" should be "an evaporator".
# WORDING: "A IndexError exception" should be "An IndexError exception".
