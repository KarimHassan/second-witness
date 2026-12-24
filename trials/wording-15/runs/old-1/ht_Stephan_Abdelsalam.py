import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

RHOL, RHOG, MUL, KL = 567.0, 18.09, 156e-6, 0.086
CPL, HVAP, SIGMA, TSAT = 2730.0, 272e3, 0.0082, 437.5
KW, RHOW, CPW = 401.0, 8960.0, 384.0
G = 9.80665

PROPS = dict(rhol=RHOL, rhog=RHOG, mul=MUL, kl=KL, Cpl=CPL, Hvap=HVAP,
             sigma=SIGMA, Tsat=TSAT)
WALL = dict(kw=KW, rhow=RHOW, Cpw=CPW)

# Contact angles of Stephan and Abdelsalam (1980), degrees
ANGLES = {"water": 45.0, "hydrocarbon": 35.0, "cryogenic": 1.0,
          "refrigerant": 35.0}
# Exponent on X1, and therefore on q
EXPONENTS = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
             "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(correlation, q, angle):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog)))
    # theta=35: 0.511*sqrt(0.0164/(9.80665*548.91)) = 8.919e-4 m
    d = 0.0146*angle*np.sqrt(2*SIGMA/(G*(RHOL - RHOG)))
    # alpha = kl/(rhol*Cpl) = 0.086/(567*2730) = 5.556e-8 m^2/s
    a = KL/(RHOL*CPL)
    X1 = q*d/(KL*TSAT)
    X2 = a**2*RHOL/(SIGMA*d)
    X3 = CPL*TSAT*d**2/a**2
    X4 = HVAP*d**2/a**2
    X5 = RHOG/RHOL
    X6 = CPL*MUL/KL
    X7 = RHOW*CPW*KW/(RHOL*CPL*KL)
    X8 = (RHOL - RHOG)/RHOL
    if correlation == "general":
        nu = 0.23*X1**0.674*X2**0.35*X3**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        nu = 207*X1**0.745*X5**0.581*X6**0.533
    return nu*KL/d


@pytest.mark.parametrize("q", [1e3, 2e4, 432903.0])
def test_general_heat_flux(q):
    # h = 0.23*X1^0.674*X2^0.35*X3^0.371*X5^0.297*X8^-1.73*kl/Db
    # theta=35, q=432903: X1=10.26, X2=2.393e-7, X3=3.078e14,
    # X5=0.03190, X8=0.9681, giving h of about 4.63e4 W/m^2/K
    h = Stephan_Abdelsalam(q=q, angle=35, correlation="general", **PROPS)
    assert h == pytest.approx(expected_h("general", q, 35), rel=1e-9)


@pytest.mark.parametrize("correlation", sorted(ANGLES))
@pytest.mark.parametrize("q", [1e3, 2e4, 4e5])
def test_specific_correlations_with_default_angle(correlation, q):
    # Documented equation for each fluid class, evaluated in expected_h with
    # theta = 45 (water), 35 (hydrocarbon, refrigerant), 1 (cryogenic)
    h = Stephan_Abdelsalam(q=q, correlation=correlation, **PROPS, **WALL)
    expected = expected_h(correlation, q, ANGLES[correlation])
    assert h == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_explicit_angle_is_used(correlation):
    # theta=60 replaces any automatic value: Db = 8.919e-4*60/35 = 1.529e-3 m
    h = Stephan_Abdelsalam(q=2e4, angle=60, correlation=correlation,
                           **PROPS, **WALL)
    assert h == pytest.approx(expected_h(correlation, 2e4, 60), rel=1e-9)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_excess_temperature_form(correlation):
    # q = h*Te and h = C*q^n, so h = (C*Te^n)^(1/(1-n)),
    # where C is h evaluated at q = 1 W/m^2
    n = EXPONENTS[correlation]
    Te = 16.2
    C = expected_h(correlation, 1.0, 40)
    expected = (C*Te**n)**(1/(1 - n))
    h = Stephan_Abdelsalam(Te=Te, angle=40, correlation=correlation,
                           **PROPS, **WALL)
    assert h == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_excess_temperature_and_heat_flux_agree(correlation):
    # At the same operating point q = h*Te
    h_Te = Stephan_Abdelsalam(Te=10.0, angle=35, correlation=correlation,
                              **PROPS, **WALL)
    h_q = Stephan_Abdelsalam(q=h_Te*10.0, angle=35, correlation=correlation,
                             **PROPS, **WALL)
    assert h_q == pytest.approx(h_Te, rel=1e-8)


@pytest.mark.parametrize("correlation", sorted(EXPONENTS))
def test_heat_flux_power_law(correlation):
    # h is proportional to q^n, so h(10q)/h(q) = 10^n
    h1 = Stephan_Abdelsalam(q=1e4, angle=35, correlation=correlation,
                            **PROPS, **WALL)
    h2 = Stephan_Abdelsalam(q=1e5, angle=35, correlation=correlation,
                            **PROPS, **WALL)
    assert h2/h1 == pytest.approx(10**EXPONENTS[correlation], rel=1e-9)

# LOOKS WRONG: the example gives h = 26722 for the general correlation, but the stated equation gives about 1.44e5; I expected them to agree, and 26722 is reproduced if Hvap replaces Cpl*Tsat in X3 (that is, X4 is used), so either the equation or the code behind the example needs checking against the paper.
# LOOKS WRONG: the default rhow is 8.96 kg/m^3, I would expect 8960 kg/m^3, because 8.96 is the density of copper in g/cm^3 and this changes X7 in the cryogenic correlation.
# LOOKS WRONG: Tsat is documented in Pa, I would expect K, because it is a saturation temperature.
# LOOKS WRONG: an IndexError is documented for an unknown correlation name, I would expect a KeyError, because the lookup is described as being in a dictionary.
# NOT SETTLED: the contact angle for the 'general' correlation when angle is omitted is not given; which value should it use?
