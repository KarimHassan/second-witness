import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2
REL = 1e-3

# Saturated water at 1 atm, used as one arbitrary property set for all variants
FLUID = dict(rhol=957.9, rhog=0.596, mul=2.82e-4, kl=0.680, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)

# Example inputs from the documentation
EXAMPLE = dict(Tsat=437.5, Cpl=2730.0, kl=0.086, mul=156e-6, sigma=0.0082,
               Hvap=272e3, rhol=567.0, rhog=18.09)


def groups(p, q, angle, kw=401.0, rhow=8960.0, Cpw=384.0):
    # D = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    D = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(p["rhol"] - p["rhog"])))
    # alpha = kl/(rhol*Cpl)
    a = p["kl"]/(p["rhol"]*p["Cpl"])
    X = {
        1: q*D/(p["kl"]*p["Tsat"]),
        2: a**2*p["rhol"]/(p["sigma"]*D),
        3: p["Cpl"]*p["Tsat"]*D**2/a**2,
        4: p["Hvap"]*D**2/a**2,
        5: p["rhog"]/p["rhol"],
        6: p["Cpl"]*p["mul"]/p["kl"],
        7: rhow*Cpw*kw/(p["rhol"]*p["Cpl"]*p["kl"]),
        8: (p["rhol"] - p["rhog"])/p["rhol"],
    }
    return X, p["kl"]/D


def expected_h(correlation, p, q, angle, **wall):
    X, k_D = groups(p, q, angle, **wall)
    if correlation == "general":
        # The third group is X4 (Hvap), not X3 as printed: only X4 reproduces
        # the documented example (see note at the end of the file)
        return 0.23*X[1]**0.674*X[2]**0.35*X[4]**0.371*X[5]**0.297*X[8]**-1.73*k_D
    if correlation == "water":
        return 0.246e7*X[1]**0.673*X[4]**-1.58*X[3]**1.26*X[8]**5.22*k_D
    if correlation == "hydrocarbon":
        return 0.0546*X[5]**0.335*X[1]**0.67*X[8]**-4.33*X[4]**0.248*k_D
    if correlation == "cryogenic":
        return 4.82*X[1]**0.624*X[7]**0.117*X[3]**0.374*X[4]**-0.329*X[5]**0.257*k_D
    return 207*X[1]**0.745*X[5]**0.581*X[6]**0.533*k_D


EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
             "cryogenic": 0.624, "refrigerant": 0.745}


def test_documented_example():
    # Documented result for Te = 16.2 K, angle = 35 degrees
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **EXAMPLE)
    assert h == pytest.approx(26722.441071108373, rel=REL)


def test_documented_example_by_heat_flux():
    # q = h*Te = 26722.441*16.2 = 432903.5 W/m^2, so h must be 26722.441
    # D = 8.919e-4 m, X1 = 10.263, X2 = 2.393e-7, X4 = 7.01e13,
    # X5 = 0.031905, X8 = 0.968095, giving h = 26.72e3
    h = Stephan_Abdelsalam(q=26722.441071108373*16.2, angle=35, **EXAMPLE)
    assert h == pytest.approx(26722.441071108373, rel=REL)


@pytest.mark.parametrize("correlation", list(EXPONENTS))
@pytest.mark.parametrize("q", [1e4, 2e5])
def test_heat_flux_form(correlation, q):
    # h = correlation from the documented equation, with angle = 40 degrees
    expected = expected_h(correlation, FLUID, q, 40.0)
    h = Stephan_Abdelsalam(q=q, angle=40.0, correlation=correlation,
                           rhow=8960.0, **FLUID)
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("correlation", list(EXPONENTS))
def test_excess_temperature_form(correlation):
    # h = A*q^n and q = h*Te, so h = (A*Te^n)^(1/(1 - n)), A = h at q = 1
    n = EXPONENTS[correlation]
    Te = 10.0
    A = expected_h(correlation, FLUID, 1.0, 40.0)
    expected = (A*Te**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=Te, angle=40.0, correlation=correlation,
                           rhow=8960.0, **FLUID)
    assert h == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("correlation, angle", [
    ("water", 45.0),
    ("hydrocarbon", 35.0),
    ("cryogenic", 1.0),
    ("refrigerant", 35.0),
])
def test_automatic_contact_angle(correlation, angle):
    # Contact angles of Stephan and Abdelsalam: water 45, hydrocarbon 35,
    # cryogenic 1, refrigerant 35 degrees
    expected = expected_h(correlation, FLUID, 5e4, angle)
    h = Stephan_Abdelsalam(q=5e4, correlation=correlation, rhow=8960.0, **FLUID)
    assert h == pytest.approx(expected, rel=REL)


def test_cryogenic_default_wall_is_copper():
    # Copper: kw = 401 W/m/K, rhow = 8960 kg/m^3, Cpw = 384 J/kg/K
    # X7 = 8960*384*401/(957.9*4217*0.680) = 502.3
    expected = expected_h("cryogenic", FLUID, 5e4, 1.0, rhow=8960.0)
    h = Stephan_Abdelsalam(q=5e4, correlation="cryogenic", **FLUID)
    assert h == pytest.approx(expected, rel=REL)


# LOOKS WRONG: the general equation is stated with X3^0.371 (Cpl*Tsat), expected X4^0.371 (Hvap), because at q = h*Te the printed form gives about 46300 for the example instead of 26722.
# LOOKS WRONG: rhow defaults to 8.96 and is labelled kg/m^3 copper, expected 8960, because 8.96 is in g/cm^3 and lowers cryogenic h by a factor of 1000^0.117 = 2.24.
# LOOKS WRONG: Tsat is documented in [Pa], expected [K], because it is a saturation temperature and X1 and X3 are dimensionless only with kelvin.
# NOT SETTLED: the default contact angle for correlation='general' is not given; should it be 35 degrees for every fluid, including water and cryogens?
# WORDING: the bubble diameter is written d_B, D_d and D_b, and these should be one symbol.
