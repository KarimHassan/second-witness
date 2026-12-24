import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU

CASES = [(0.1, 0.2), (1.0, 0.5), (2.5, 0.9), (5.0, 0.7), (3.0, 1.0)]


def parallel(NTU, Cr):
    # (1 - exp[-NTU(1+Cr)]) / (1+Cr)
    return (1.0 - np.exp(-NTU*(1.0 + Cr)))/(1.0 + Cr)


def counterflow(NTU, Cr):
    # Cr = 1: NTU/(1+NTU)
    if Cr == 1:
        return NTU/(1.0 + NTU)
    # Cr < 1: (1 - exp[-NTU(1-Cr)]) / (1 - Cr exp[-NTU(1-Cr)])
    e = np.exp(-NTU*(1.0 - Cr))
    return (1.0 - e)/(1.0 - Cr*e)


def one_shell(NTU, Cr):
    # 2 / {1 + Cr + sqrt(1+Cr^2) (1+exp[-NTU sqrt(1+Cr^2)]) / (1-exp[-NTU sqrt(1+Cr^2)])}
    s = np.sqrt(1.0 + Cr**2)
    e = np.exp(-NTU*s)
    return 2.0/(1.0 + Cr + s*(1.0 + e)/(1.0 - e))


def shells(NTU, Cr, n):
    # Each shell receives NTU/n
    e1 = one_shell(NTU/n, Cr)
    # Cr = 1 limit of the series formula: n e1 / (1 + (n-1) e1)
    if Cr == 1:
        return n*e1/(1.0 + (n - 1)*e1)
    # (r^n - 1)/(r^n - Cr), with r = (1 - e1 Cr)/(1 - e1)
    r = (1.0 - e1*Cr)/(1.0 - e1)
    return (r**n - 1.0)/(r**n - Cr)


def crossflow_exact(NTU, Cr):
    # 1/Cr - exp(-Cr NTU)/(2 (Cr NTU)^2) * integral from 0 to 2 NTU sqrt(Cr) of
    # (1 + NTU - v^2/(4 Cr NTU)) exp(-v^2/(4 Cr NTU)) v I0(v) dv
    x, w = np.polynomial.legendre.leggauss(200)
    half = NTU*np.sqrt(Cr)
    v = half*(x + 1.0)
    t = v**2/(4.0*Cr*NTU)
    integral = half*np.sum(w*(1.0 + NTU - t)*np.exp(-t)*v*np.i0(v))
    return 1.0/Cr - np.exp(-Cr*NTU)/(2.0*(Cr*NTU)**2)*integral


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_parallel(NTU, Cr):
    # (1 - exp[-NTU(1+Cr)])/(1+Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='parallel')
    assert result == pytest.approx(parallel(NTU, Cr), rel=1e-10)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_counterflow(NTU, Cr):
    # counterflow equation; at (3, 1) this is 3/(1+3) = 0.75
    result = effectiveness_from_NTU(NTU, Cr, subtype='counterflow')
    assert result == pytest.approx(counterflow(NTU, Cr), rel=1e-10)


def test_default_subtype_is_counterflow():
    # NTU=5, Cr=0.7: exp(-1.5)=0.2231302; 0.7768698/(1-0.1561911)=0.920670
    assert effectiveness_from_NTU(5.0, 0.7) == pytest.approx(counterflow(5.0, 0.7), rel=1e-10)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_one_shell(NTU, Cr):
    # epsilon_1 equation with the full NTU
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T')
    assert result == pytest.approx(one_shell(NTU, Cr), rel=1e-10)


@pytest.mark.parametrize("n", [2, 3, 7, 50])
@pytest.mark.parametrize("NTU,Cr", [(1.0, 0.5), (2.5, 0.9), (5.0, 0.7)])
def test_multiple_shells(NTU, Cr, n):
    # (r^n - 1)/(r^n - Cr), epsilon_1 evaluated at NTU/n
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(shells(NTU, Cr, n), rel=1e-9)


@pytest.mark.parametrize("n", [2, 4])
def test_multiple_shells_balanced_streams(n):
    # Cr=1 limit: n e1/(1 + (n-1) e1), e1 evaluated at 3/n
    result = effectiveness_from_NTU(3.0, 1.0, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(shells(3.0, 1.0, n), rel=1e-9)


def test_many_shells_approach_counterflow():
    # n -> infinity gives the counterflow value, 0.920670 at NTU=5, Cr=0.7
    result = effectiveness_from_NTU(5.0, 0.7, subtype='S&T', n_shell_tube=1000)
    assert result == pytest.approx(counterflow(5.0, 0.7), rel=1e-5)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_crossflow_exact(NTU, Cr):
    # documented integral, by 200-point Gauss-Legendre quadrature
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(crossflow_exact(NTU, Cr), rel=1e-7)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_crossflow_approximate(NTU, Cr):
    # Bergman et al. [1]: 1 - exp[(1/Cr) NTU^0.22 {exp(-Cr NTU^0.78) - 1}]
    expected = 1.0 - np.exp(NTU**0.22*(np.exp(-Cr*NTU**0.78) - 1.0)/Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_crossflow_mixed_cmax(NTU, Cr):
    # (1/Cr)(1 - exp{-Cr[1 - exp(-NTU)]})
    expected = (1.0 - np.exp(-Cr*(1.0 - np.exp(-NTU))))/Cr
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_crossflow_mixed_cmin(NTU, Cr):
    # 1 - exp(-(1/Cr){1 - exp(-Cr NTU)})
    expected = 1.0 - np.exp(-(1.0 - np.exp(-Cr*NTU))/Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("subtype", ['boiler', 'condenser', 'counterflow', 'parallel',
                                     'S&T', 'crossflow', 'crossflow approximate',
                                     'crossflow, mixed Cmin', 'crossflow, mixed Cmax'])
@pytest.mark.parametrize("NTU", [0.3, 2.0])
def test_zero_capacity_ratio(subtype, NTU):
    # Cr=0: 1 - exp(-NTU) for every arrangement
    result = effectiveness_from_NTU(NTU, 0.0, subtype=subtype)
    assert result == pytest.approx(1.0 - np.exp(-NTU), rel=1e-10)


@pytest.mark.parametrize("subtype,n,expected", [
    ('parallel', None, 0.5881156068417585),  # (1-exp(-8.5))/1.7
    ('crossflow', None, 0.84448217997),      # documented integral example
    ('counterflow', None, 0.920670368605),   # 0.7768698/0.8438089
    ('S&T', None, 0.683497704431),           # epsilon_1 at NTU=5
    ('S&T', 50, 0.920505870278),             # series formula, NTU_1=0.1
])
def test_documented_examples(subtype, n, expected):
    result = effectiveness_from_NTU(5, 0.7, subtype=subtype, n_shell_tube=n)
    assert result == pytest.approx(expected, rel=1e-9)


def test_documented_rating_example():
    # Cmin=0.725*1900=1377.5, Cmax=5.2*1860=9672
    Cr = 1377.5/9672.0
    # NTU=275*10.82/1377.5
    NTU = 275*10.82/1377.5
    # (1/Cr)(1 - exp{-Cr[1 - exp(-NTU)]}) = 0.831218036142
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(0.831218036142, rel=1e-9)


# LOOKS WRONG: the approximate unmixed crossflow equation has exp[Cr NTU^0.78] - 1, but it should be exp[-Cr NTU^0.78] - 1, because the printed form gives a negative effectiveness (the tests use the corrected sign).
# LOOKS WRONG: the multi-shell equation raises the first bracketed ratio to the power 2, but it should be the power n as in the denominator, because the printed form is only right for two shells.
# LOOKS WRONG: the multi-shell equation is given with no Cr = 1 case, but it is 0/0 there and should be stated as n e1/(1 + (n-1) e1).
# LOOKS WRONG: n denotes both the tube passes ("2n tube passes") and the number of shells in the exponent, but these need separate symbols because they are independent quantities.

# WORDING: "at a specified heat capacity rate" should be "at a specified heat capacity rate ratio".
# WORDING: in the subtype list, a comma is missing between 'crossflow' and 'crossflow approximate'.
