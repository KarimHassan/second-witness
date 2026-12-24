import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2
REL = 1e-3

# Inputs of the documented example (a hydrocarbon-like fluid)
FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)  # copper, SI units

# Contact angles of Stephan and Abdelsalam (1980), degrees
PAPER_ANGLES = {"water": 45.0, "hydrocarbon": 35.0,
                "cryogenic": 1.0, "refrigerant": 35.0}

# Exponent on X1 (and so on q) in each documented correlation
Q_EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
               "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(correlation, q, angle, fluid=FLUID, wall=WALL):
    rhol, rhog, kl, Cpl = fluid["rhol"], fluid["rhog"], fluid["kl"], fluid["Cpl"]
    sigma, Tsat = fluid["sigma"], fluid["Tsat"]
    dB = 0.0146*angle*np.sqrt(2*sigma/(G*(rhol - rhog)))  # angle in degrees
    alpha = kl/(rhol*Cpl)
    X1 = q*dB/(kl*Tsat)
    X2 = alpha**2*rhol/(sigma*dB)
    X3 = Cpl*Tsat*dB**2/alpha**2
    X4 = fluid["Hvap"]*dB**2/alpha**2
    X5 = rhog/rhol
    X6 = Cpl*fluid["mul"]/kl
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(rhol*Cpl*kl)
    X8 = (rhol - rhog)/rhol
    if correlation == "general":
        Nu = 0.23*X1**0.674*X2**0.35*X3**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*kl/dB


def test_documented_example():
    # value printed in the docstring example (Te = 16.2 K, angle = 35 deg)
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-6)


@pytest.mark.parametrize("correlation", list(Q_EXPONENTS))
@pytest.mark.parametrize("q", [5e3, 3e4, 2e5])
def test_heat_flux_form_with_explicit_angle(correlation, q):
    h = Stephan_Abdelsalam(q=q, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    # h = (documented Nu)*kl/dB, evaluated in expected_h with angle = 35
    assert h == pytest.approx(expected_h(correlation, q, 35.0), rel=REL)


@pytest.mark.parametrize("correlation", list(PAPER_ANGLES))
def test_automatic_contact_angle(correlation):
    h = Stephan_Abdelsalam(q=3e4, correlation=correlation, **FLUID, **WALL)
    # angle from the paper: water 45, hydrocarbon 35, cryogenic 1, refrigerant 35
    expected = expected_h(correlation, 3e4, PAPER_ANGLES[correlation])
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("correlation", list(Q_EXPONENTS))
def test_user_angle_overrides_automatic_angle(correlation):
    h = Stephan_Abdelsalam(q=3e4, angle=60, correlation=correlation,
                           **FLUID, **WALL)
    # same equation with dB computed from 60 deg
    assert h == pytest.approx(expected_h(correlation, 3e4, 60.0), rel=REL)


@pytest.mark.parametrize("correlation", list(Q_EXPONENTS))
def test_excess_temperature_form(correlation):
    Te = 12.0
    n = Q_EXPONENTS[correlation]
    h = Stephan_Abdelsalam(Te=Te, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    # h = A*q**n and q = h*Te, so h = (A*Te**n)**(1/(1-n)), A = h at q = 1
    A = expected_h(correlation, 1.0, 35.0)
    expected = (A*Te**n)**(1.0/(1.0 - n))
    assert h == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("correlation", list(Q_EXPONENTS))
def test_excess_temperature_and_heat_flux_are_consistent(correlation):
    h_Te = Stephan_Abdelsalam(Te=12.0, angle=35, correlation=correlation,
                              **FLUID, **WALL)
    h_q = Stephan_Abdelsalam(q=h_Te*12.0, angle=35, correlation=correlation,
                             **FLUID, **WALL)
    # q = h*Te, so both forms must give the same h
    assert h_q == pytest.approx(h_Te, rel=1e-9)


@pytest.mark.parametrize("correlation", list(Q_EXPONENTS))
def test_heat_flux_exponent(correlation):
    h1 = Stephan_Abdelsalam(q=1e4, angle=35, correlation=correlation,
                            **FLUID, **WALL)
    h2 = Stephan_Abdelsalam(q=2e4, angle=35, correlation=correlation,
                            **FLUID, **WALL)
    # h(2q)/h(q) = 2**n, with n the documented exponent on X1
    assert h2/h1 == pytest.approx(2.0**Q_EXPONENTS[correlation], rel=1e-9)


def test_general_is_default_correlation():
    h_default = Stephan_Abdelsalam(q=3e4, angle=35, **FLUID)
    # signature default is 'general': 0.23*X1^0.674*X2^0.35*X3^0.371*X5^0.297*X8^-1.73*kl/dB
    assert h_default == pytest.approx(expected_h("general", 3e4, 35.0), rel=REL)


def test_cryogenic_default_wall_is_copper():
    # liquid nitrogen-like properties
    fluid = dict(rhol=807.0, rhog=4.6, mul=1.6e-4, kl=0.14, Cpl=2040.0,
                 Hvap=199e3, sigma=0.0089, Tsat=77.4)
    h = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", **fluid)
    # documented default: copper, kw = 401 W/m/K, rhow = 8960 kg/m^3, Cpw = 384 J/kg/K
    expected = expected_h("cryogenic", 2e4, 1.0, fluid=fluid, wall=WALL)
    assert h == pytest.approx(expected, rel=REL)


# LOOKS WRONG: default rhow=8.96 with unit kg/m^3 "copper", I would expect 8960 kg/m^3, because 8.96 is copper's density in g/cm^3 and it lowers the cryogenic X7^0.117 factor.
# LOOKS WRONG: Tsat is documented in [Pa], I would expect [K], because it is a saturation temperature used in q*Dd/(kl*Tsat) and Cpl*Tsat*Dd^2/alpha^2.
# LOOKS WRONG: an IndexError is documented for an unknown correlation in a dictionary, I would expect KeyError (or ValueError), because a failed dictionary lookup does not raise IndexError.

# NOT SETTLED: the contact angle for correlation='general' when angle is omitted is not stated, so which value should the general correlation use by default?
