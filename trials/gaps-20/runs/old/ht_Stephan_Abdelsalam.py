import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

# Gravity is not specified (9.80665 vs 9.81); this tolerance covers either.
RTOL = 2e-3
G = 9.80665

WATER = dict(rhol=958.0, rhog=0.597, mul=2.82e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)
ORGANIC = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
               Hvap=272e3, sigma=0.0082, Tsat=437.5)
NITROGEN = dict(rhol=807.0, rhog=4.6, mul=1.6e-4, kl=0.14, Cpl=2040.0,
                Hvap=199e3, sigma=0.0089, Tsat=77.4)
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)


def groups(p, angle, q):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    D = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(p["rhol"] - p["rhog"])))
    # alpha = kl/(rhol*Cpl)
    a = p["kl"]/(p["rhol"]*p["Cpl"])
    return dict(
        D=D,
        X1=q*D/(p["kl"]*p["Tsat"]),
        X3=p["Cpl"]*p["Tsat"]*D**2/a**2,
        X4=p["Hvap"]*D**2/a**2,
        X5=p["rhog"]/p["rhol"],
        X6=p["Cpl"]*p["mul"]/p["kl"],
        X7=WALL["rhow"]*WALL["Cpw"]*WALL["kw"]/(p["rhol"]*p["Cpl"]*p["kl"]),
        X8=(p["rhol"] - p["rhog"])/p["rhol"],
    )


def water_h(q):
    x = groups(WATER, 45.0, q)
    # h = 0.246e7 * X1^0.673 * X4^-1.58 * X3^1.26 * X8^5.22 * kl/Db
    return (0.246e7*x["X1"]**0.673*x["X4"]**-1.58*x["X3"]**1.26
            * x["X8"]**5.22*WATER["kl"]/x["D"])


def hydrocarbon_h(q):
    x = groups(ORGANIC, 35.0, q)
    # h = 0.0546 * X5^0.335 * X1^0.67 * X8^-4.33 * X4^0.248 * kl/Db
    return (0.0546*x["X5"]**0.335*x["X1"]**0.67*x["X8"]**-4.33
            * x["X4"]**0.248*ORGANIC["kl"]/x["D"])


def cryogenic_h(q):
    x = groups(NITROGEN, 1.0, q)
    # h = 4.82 * X1^0.624 * X7^0.117 * X3^0.374 * X4^-0.329 * X5^0.257 * kl/Db
    return (4.82*x["X1"]**0.624*x["X7"]**0.117*x["X3"]**0.374
            * x["X4"]**-0.329*x["X5"]**0.257*NITROGEN["kl"]/x["D"])


def refrigerant_h(q):
    x = groups(ORGANIC, 35.0, q)
    # h = 207 * X1^0.745 * X5^0.581 * X6^0.533 * kl/Db
    return (207*x["X1"]**0.745*x["X5"]**0.581*x["X6"]**0.533
            * ORGANIC["kl"]/x["D"])


CASES = [
    # name, fluid, angle passed explicitly, extra arguments, expected(q), n in h ~ q^n
    ("water", WATER, 45.0, {}, water_h, 0.673),
    ("hydrocarbon", ORGANIC, 35.0, {}, hydrocarbon_h, 0.67),
    ("cryogenic", NITROGEN, 1.0, WALL, cryogenic_h, 0.624),
    ("refrigerant", ORGANIC, 35.0, {}, refrigerant_h, 0.745),
]


@pytest.mark.parametrize("name,fluid,angle,extra,expected,n", CASES)
@pytest.mark.parametrize("q", [1e4, 5e4])
def test_heat_flux_form(name, fluid, angle, extra, expected, n, q):
    h = Stephan_Abdelsalam(q=q, angle=angle, correlation=name, **fluid, **extra)
    # expected(q) is the documented equation, written out above
    assert h == pytest.approx(expected(q), rel=RTOL)


@pytest.mark.parametrize("name,fluid,angle,extra,expected,n", CASES)
def test_excess_temperature_form(name, fluid, angle, extra, expected, n):
    Te = 10.0
    h = Stephan_Abdelsalam(Te=Te, angle=angle, correlation=name, **fluid, **extra)
    # h = A*q^n and q = h*Te, so h = (A*Te^n)^(1/(1-n)), with A = expected(1)
    assert h == pytest.approx((expected(1.0)*Te**n)**(1/(1 - n)), rel=3*RTOL)


def test_general_heat_flux_exponent():
    low = Stephan_Abdelsalam(q=1e4, angle=35.0, **ORGANIC)
    high = Stephan_Abdelsalam(q=2e4, angle=35.0, **ORGANIC)
    # h ~ X1^0.674 and X1 ~ q, so h(2q)/h(q) = 2^0.674
    assert high/low == pytest.approx(2**0.674, rel=1e-9)


def test_general_excess_temperature_exponent():
    low = Stephan_Abdelsalam(Te=8.0, angle=35.0, **ORGANIC)
    high = Stephan_Abdelsalam(Te=16.0, angle=35.0, **ORGANIC)
    # h ~ Te^(0.674/(1 - 0.674)), so the ratio is 2^(0.674/0.326)
    assert high/low == pytest.approx(2**(0.674/0.326), rel=1e-9)


def test_general_temperature_and_flux_forms_agree():
    h = Stephan_Abdelsalam(Te=16.2, angle=35.0, **ORGANIC)
    # q = h*Te = h*16.2
    assert Stephan_Abdelsalam(q=h*16.2, angle=35.0, **ORGANIC) == pytest.approx(h, rel=1e-6)


# NOT SETTLED: The general equation uses X3 (Cp*Tsat) with exponent 0.371, but the documented example 26722.44 matches X4 (Hvap) instead (X3 gives a result several times larger); I would expect X4, so should the equation be corrected, or the code and example?
# NOT SETTLED: The default rhow=8.96 is copper's density in g/cm^3 although the unit given is kg/m^3; I would expect 8960, so which value should the cryogenic correlation use by default?
# NOT SETTLED: The automatic contact angles are not stated, including the one for 'general'; what are they (I would expect water 45, hydrocarbon and refrigerant 35, cryogenic 1 degrees)?
# NOT SETTLED: The result when both Te and q are supplied is not stated; which takes precedence, or should this raise an error?
