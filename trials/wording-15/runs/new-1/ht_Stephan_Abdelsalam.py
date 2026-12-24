import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

# Fluid from the documented example
FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)
G = 9.80665  # standard gravity, m/s^2
Q = 1e5  # W/m^2
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)  # copper

# Contact angles from Stephan & Abdelsalam (1980), degrees
ANGLES = {"water": 45.0, "hydrocarbon": 35.0, "cryogenic": 1.0,
          "refrigerant": 35.0}


def expected_h(q, theta, correlation, kw=401.0, rhow=8960.0, Cpw=384.0):
    f = FLUID
    # Db = 0.0146*theta*sqrt(2*0.0082/(9.80665*(567-18.09)))
    #    = 8.919e-4 m at theta = 35
    d = 0.0146*theta*np.sqrt(2*f["sigma"]/(G*(f["rhol"] - f["rhog"])))
    # alpha = 0.086/(567*2730) = 5.556e-8 m^2/s
    a = f["kl"]/(f["rhol"]*f["Cpl"])
    X1 = q*d/(f["kl"]*f["Tsat"])                 # q*d/(0.086*437.5)
    X2 = a**2*f["rhol"]/(f["sigma"]*d)           # a^2*567/(0.0082*d)
    X3 = f["Cpl"]*f["Tsat"]*d**2/a**2            # 2730*437.5*d^2/a^2
    X4 = f["Hvap"]*d**2/a**2                     # 272000*d^2/a^2
    X5 = f["rhog"]/f["rhol"]                     # 18.09/567 = 0.031905
    X6 = f["Cpl"]*f["mul"]/f["kl"]               # 2730*156e-6/0.086 = 4.952
    X7 = rhow*Cpw*kw/(f["rhol"]*f["Cpl"]*f["kl"])  # rhow*Cpw*kw/(567*2730*0.086)
    X8 = (f["rhol"] - f["rhog"])/f["rhol"]       # 548.91/567 = 0.968095

    if correlation == "general":
        # X4 (not the X3 printed in the docstring) carries the 0.371 exponent:
        # only X4 reproduces the textbook example of 26722 W/m^2/K
        nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        nu = 207*X1**0.745*X5**0.581*X6**0.533
    return nu*f["kl"]/d


EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
             "cryogenic": 0.624, "refrigerant": 0.745}


def test_documented_example():
    # value printed in the docstring, taken from Serth
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-6)


def test_general_from_heat_flux_of_example():
    # q = h*Te = 26722.44*16.2 = 432904 W/m^2
    # X1 = 10.262, X2 = 2.393e-7, X4 = 7.010e13, X5 = 0.031905, X8 = 0.968095
    # h = 0.23*X1^0.674*X2^0.35*X4^0.371*X5^0.297*X8^-1.73*0.086/8.919e-4
    #   = 26722 W/m^2/K
    h = Stephan_Abdelsalam(q=26722.441071108373*16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-6)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_each_correlation_from_heat_flux(correlation):
    # arithmetic in expected_h, with q = 1e5 and theta = 35
    h = Stephan_Abdelsalam(q=Q, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    assert h == pytest.approx(expected_h(Q, 35.0, correlation), rel=1e-6)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_each_correlation_from_excess_temperature(correlation):
    # h = A*q^n and q = h*Te, so h = (A*Te^n)^(1/(1-n)),
    # where A = h evaluated at q = 1 W/m^2
    Te = 10.0
    n = EXPONENTS[correlation]
    A = expected_h(1.0, 35.0, correlation)
    expected = (A*Te**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=Te, angle=35, correlation=correlation,
                           **FLUID, **WALL)
    assert h == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("correlation", sorted(ANGLES))
def test_automatic_contact_angle(correlation):
    # theta: water 45, hydrocarbon 35, cryogenic 1, refrigerant 35
    h = Stephan_Abdelsalam(q=Q, correlation=correlation, **FLUID, **WALL)
    expected = expected_h(Q, ANGLES[correlation], correlation)
    assert h == pytest.approx(expected, rel=1e-6)


def test_supplied_angle_overrides_automatic_angle():
    # water would select 45; the supplied 60 must be used in Db
    h = Stephan_Abdelsalam(q=Q, angle=60, correlation="water", **FLUID)
    assert h == pytest.approx(expected_h(Q, 60.0, "water"), rel=1e-6)


def test_default_wall_is_copper():
    # copper: k = 401 W/m/K, rho = 8960 kg/m^3, Cp = 384 J/kg/K
    # X7 = 8960*384*401/(567*2730*0.086) in the cryogenic equation
    h = Stephan_Abdelsalam(q=Q, correlation="cryogenic", **FLUID)
    assert h == pytest.approx(expected_h(Q, 1.0, "cryogenic"), rel=1e-6)


def test_unknown_correlation_raises_index_error():
    with pytest.raises(IndexError):
        Stephan_Abdelsalam(q=Q, correlation="not a correlation", **FLUID)


# LOOKS WRONG: the general equation uses X3^0.371 (Cpl*Tsat*Db^2/alpha^2), expected X4^0.371 (Hvap*Db^2/alpha^2), because the documented example gives 26722 with X4 but about 46270 with X3.
# LOOKS WRONG: rhow defaults to 8.96 kg/m^3, expected 8960 kg/m^3 for copper, because 8.96 is the value in g/cm^3 and lowers cryogenic h by a factor of 1000^0.117, about 2.24.
# LOOKS WRONG: Tsat is documented in [Pa], expected [K], because it is a saturation temperature and the example passes 437.5 K.
# NOT SETTLED: the contact angle for 'general' when angle is omitted is not stated; which angle should be used?
# WORDING: the diameter is written as D_d, D_b and d_B, and K_L appears for k_L; use one symbol for each quantity.
