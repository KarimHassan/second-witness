import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def approx(value, rel=1e-9):
    return pytest.approx(value, rel=rel, abs=1e-12)


def one_shell(NTU, Cr):
    # Documented eps_1 equation
    s = np.sqrt(1 + Cr**2)
    e = np.exp(-NTU * s)
    return 2 / (1 + Cr + s * (1 + e) / (1 - e))


def multi_shell(NTU, Cr, n):
    # Bergman Eq. 11.31: both powers are n, and each shell has NTU/n
    e1 = one_shell(NTU / n, Cr)
    r = ((1 - e1 * Cr) / (1 - e1)) ** n
    return (r - 1) / (r - Cr)


def crossflow_exact(NTU, Cr):
    # Documented Triboix integral with x = v^2/(4 Cr NTU), v dv = 2 Cr NTU dx:
    # eps = 1/Cr - exp(-Cr NTU)/(Cr NTU) *
    #       int_0^NTU (1 + NTU - x) exp(-x) I0(2 sqrt(Cr NTU x)) dx
    t, w = np.polynomial.legendre.leggauss(100)
    x = 0.5 * NTU * (t + 1)
    f = (1 + NTU - x) * np.exp(-x) * np.i0(2 * np.sqrt(Cr * NTU * x))
    integral = 0.5 * NTU * np.sum(w * f)
    return 1 / Cr - np.exp(-Cr * NTU) / (Cr * NTU) * integral


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 1.0), (2, 0.25)])
def test_parallel(NTU, Cr):
    # (1 - exp(-NTU(1+Cr)))/(1+Cr); (5, 0.7): (1 - e^-8.5)/1.7 = 0.588116
    expected = (1 - np.exp(-NTU * (1 + Cr))) / (1 + Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='parallel')
    assert result == approx(expected)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 0.9), (2, 0.25)])
def test_counterflow(NTU, Cr):
    # (1 - exp(-NTU(1-Cr)))/(1 - Cr exp(-NTU(1-Cr)))
    # (5, 0.7): (1 - e^-1.5)/(1 - 0.7 e^-1.5) = 0.920670
    e = np.exp(-NTU * (1 - Cr))
    expected = (1 - e) / (1 - Cr * e)
    result = effectiveness_from_NTU(NTU, Cr, subtype='counterflow')
    assert result == approx(expected)


@pytest.mark.parametrize("NTU", [0.1, 1.0, 5.0])
def test_counterflow_balanced(NTU):
    # Cr = 1: NTU/(1+NTU)
    result = effectiveness_from_NTU(NTU, 1.0, subtype='counterflow')
    assert result == approx(NTU / (1 + NTU))


def test_default_subtype_is_counterflow():
    # (1 - e^-0.5)/(1 - 0.5 e^-0.5)
    expected = (1 - np.exp(-0.5)) / (1 - 0.5 * np.exp(-0.5))
    assert effectiveness_from_NTU(1.0, 0.5) == approx(expected)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.5, 1.0), (3, 0.2)])
def test_one_shell(NTU, Cr):
    # 2/{1 + Cr + s(1+exp(-NTU s))/(1-exp(-NTU s))}, s = sqrt(1+Cr^2)
    # (5, 0.7): 2/(1.7 + 1.220656*1.004480) = 0.683498
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T')
    assert result == approx(one_shell(NTU, Cr))


@pytest.mark.parametrize("n", [2, 3, 4, 10])
@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (3, 0.2)])
def test_multiple_shells(NTU, Cr, n):
    # r = ((1 - e1 Cr)/(1 - e1))^n, eps = (r - 1)/(r - Cr), e1 at NTU/n
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=n)
    assert result == approx(multi_shell(NTU, Cr, n))


def test_multiple_shells_balanced():
    # Limit Cr -> 1 of the series equation: n e1/(1 + (n-1) e1), n = 3
    e1 = one_shell(2.0 / 3, 1.0)
    expected = 3 * e1 / (1 + 2 * e1)
    result = effectiveness_from_NTU(2.0, 1.0, subtype='S&T', n_shell_tube=3)
    assert result == approx(expected)


def test_fifty_shells_documented_example():
    # Documented value, just below counterflow 0.920670
    result = effectiveness_from_NTU(5, 0.7, subtype='S&T', n_shell_tube=50)
    assert result == approx(0.920505870278)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 1.0), (3, 0.2)])
def test_crossflow_exact(NTU, Cr):
    # Triboix integral evaluated by Gauss-Legendre quadrature (see helper)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == approx(crossflow_exact(NTU, Cr), rel=1e-7)


def test_crossflow_exact_documented_example():
    result = effectiveness_from_NTU(5, 0.7, subtype='crossflow')
    assert result == approx(0.84448217997)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 1.0), (3, 0.2)])
def test_crossflow_approximate(NTU, Cr):
    # Bergman Eq. 11.32:
    # 1 - exp[(1/Cr) NTU^0.22 {exp(-Cr NTU^0.78) - 1}]
    # (1, 0.5): 1 - exp(2 (e^-0.5 - 1)) = 0.5447
    expected = 1 - np.exp(NTU**0.22 / Cr * (np.exp(-Cr * NTU**0.78) - 1))
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow approximate')
    assert result == approx(expected)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 1.0), (3, 0.2)])
def test_crossflow_mixed_cmax(NTU, Cr):
    # (1/Cr)(1 - exp{-Cr[1 - exp(-NTU)]})
    expected = (1 - np.exp(-Cr * (1 - np.exp(-NTU)))) / Cr
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == approx(expected)


@pytest.mark.parametrize("NTU,Cr", [(5, 0.7), (1, 0.5), (0.3, 1.0), (3, 0.2)])
def test_crossflow_mixed_cmin(NTU, Cr):
    # 1 - exp(-(1/Cr){1 - exp(-Cr NTU)})
    expected = 1 - np.exp(-(1 - np.exp(-Cr * NTU)) / Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmin')
    assert result == approx(expected)


@pytest.mark.parametrize("subtype", ['boiler', 'condenser'])
@pytest.mark.parametrize("NTU", [0.1, 1.0, 5.0])
def test_boiler_condenser(subtype, NTU):
    # Cr = 0: 1 - exp(-NTU)
    result = effectiveness_from_NTU(NTU, 0, subtype=subtype)
    assert result == approx(1 - np.exp(-NTU))


@pytest.mark.parametrize("subtype", [
    'counterflow', 'parallel', 'S&T', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax'])
def test_zero_capacity_ratio(subtype):
    # Documented for every arrangement at Cr = 0: 1 - e^-2 = 0.864665
    result = effectiveness_from_NTU(2.0, 0, subtype=subtype)
    assert result == approx(1 - np.exp(-2.0))


def test_documented_oil_steam_example():
    # NTU = 275*10.82/1377.5 = 2.160073, Cr = 1377.5/9672 = 0.142421
    NTU = 275 * 10.82 / 1377.5
    Cr = 1377.5 / 9672.0
    # (1/Cr)(1 - exp(-Cr(1 - exp(-NTU)))) = 0.831218
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == approx(0.831218036142)


# LOOKS WRONG: the multi-shell equation has exponent 2 in the numerator, but I expect n as in the denominator (Bergman Eq. 11.31), since 2 is only right for two shells and would not tend to counterflow.
# LOOKS WRONG: the approximate unmixed crossflow equation has exp[+Cr NTU^0.78], but I expect exp[-Cr NTU^0.78] (Bergman Eq. 11.32), since the stated sign gives negative effectiveness.
