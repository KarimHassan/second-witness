import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def close(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def one_shell(ntu, cr):
    root = np.sqrt(1.0 + cr**2)
    e = np.exp(-ntu * root)
    return 2.0 / (1.0 + cr + root * (1.0 + e) / (1.0 - e))


def crossflow_exact(ntu, cr):
    # Triboix integral from the docstring, by 200-point Gauss-Legendre quadrature
    x, w = np.polynomial.legendre.leggauss(200)
    upper = 2.0 * ntu * np.sqrt(cr)
    v = 0.5 * upper * (x + 1.0)
    s = v**2 / (4.0 * cr * ntu)
    f = (1.0 + ntu - s) * np.exp(-s) * v * np.i0(v)
    integral = 0.5 * upper * np.sum(w * f)
    return 1.0 / cr - np.exp(-cr * ntu) / (2.0 * (cr * ntu) ** 2) * integral


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.5, 1.0)])
def test_parallel(ntu, cr):
    # (1 - exp[-NTU(1+Cr)]) / (1+Cr)
    expected = (1.0 - np.exp(-ntu * (1.0 + cr))) / (1.0 + cr)
    assert effectiveness_from_NTU(ntu, cr, subtype="parallel") == close(expected)


def test_parallel_example():
    # (1 - exp(-8.5))/1.7 = 0.999796533/1.7 = 0.5881156
    result = effectiveness_from_NTU(5, 0.7, subtype="parallel")
    assert result == pytest.approx(0.5881156068417585, rel=1e-9)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (3.0, 0.99)])
def test_counterflow(ntu, cr):
    # (1 - exp[-NTU(1-Cr)]) / (1 - Cr exp[-NTU(1-Cr)])
    e = np.exp(-ntu * (1.0 - cr))
    expected = (1.0 - e) / (1.0 - cr * e)
    assert effectiveness_from_NTU(ntu, cr, subtype="counterflow") == close(expected)


@pytest.mark.parametrize("ntu", [0.5, 1.0, 4.0])
def test_counterflow_balanced(ntu):
    # Cr = 1: NTU/(1+NTU), giving 1/3, 1/2, 4/5
    expected = ntu / (1.0 + ntu)
    assert effectiveness_from_NTU(ntu, 1.0, subtype="counterflow") == close(expected)


def test_default_subtype_is_counterflow():
    # exp(-1.5) = 0.2231302; 0.7768698/(1 - 0.7*0.2231302) = 0.920670
    result = effectiveness_from_NTU(5, 0.7)
    assert result == pytest.approx(0.920670368605, rel=1e-9)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.0, 1.0)])
def test_shell_and_tube_one_shell(ntu, cr):
    # 2/{1 + Cr + sqrt(1+Cr^2) (1+exp[-NTU sqrt])/(1-exp[-NTU sqrt])}
    result = effectiveness_from_NTU(ntu, cr, subtype="S&T")
    assert result == close(one_shell(ntu, cr))


def test_shell_and_tube_example():
    # sqrt(1.49) = 1.220656; exp(-6.10328) = 0.002235
    # 2/(1.7 + 1.220656*1.004481) = 0.683498
    result = effectiveness_from_NTU(5, 0.7, subtype="S&T")
    assert result == pytest.approx(0.683497704431, rel=1e-9)


@pytest.mark.parametrize("shells", [2, 3, 5])
def test_shell_and_tube_multiple_shells(shells):
    # e1 uses NTU/n per shell; e = (r^n - 1)/(r^n - Cr), r = (1-e1 Cr)/(1-e1)
    # Exponent is n (Incropera Eq. 11.31), not the fixed 2 printed in the docstring
    ntu, cr = 4.0, 0.6
    e1 = one_shell(ntu / shells, cr)
    r = (1.0 - e1 * cr) / (1.0 - e1)
    expected = (r**shells - 1.0) / (r**shells - cr)
    result = effectiveness_from_NTU(ntu, cr, subtype="S&T", n_shell_tube=shells)
    assert result == close(expected)


def test_shell_and_tube_fifty_shells_example():
    # NTU per shell = 0.1; result is just below the counterflow value 0.920670
    result = effectiveness_from_NTU(5, 0.7, subtype="S&T", n_shell_tube=50)
    assert result == pytest.approx(0.920505870278, rel=1e-9)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.0, 1.0)])
def test_crossflow_unmixed_exact(ntu, cr):
    # 1/Cr - exp(-Cr NTU)/(2 (Cr NTU)^2) * integral from 0 to 2 NTU sqrt(Cr)
    result = effectiveness_from_NTU(ntu, cr, subtype="crossflow")
    assert result == pytest.approx(crossflow_exact(ntu, cr), rel=1e-7)


def test_crossflow_unmixed_example():
    # Docstring example value for NTU = 5, Cr = 0.7
    result = effectiveness_from_NTU(5, 0.7, subtype="crossflow")
    assert result == pytest.approx(0.84448217997, rel=1e-8)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.0, 1.0)])
def test_crossflow_approximate(ntu, cr):
    # 1 - exp[(1/Cr) NTU^0.22 (exp[-Cr NTU^0.78] - 1)], Incropera Eq. 11.32
    # The inner exponent is negative; the docstring omits this minus sign
    expected = 1.0 - np.exp(ntu**0.22 * (np.exp(-cr * ntu**0.78) - 1.0) / cr)
    result = effectiveness_from_NTU(ntu, cr, subtype="crossflow approximate")
    assert result == close(expected)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.0, 1.0)])
def test_crossflow_mixed_cmax(ntu, cr):
    # (1/Cr)(1 - exp{-Cr [1 - exp(-NTU)]})
    expected = (1.0 - np.exp(-cr * (1.0 - np.exp(-ntu)))) / cr
    result = effectiveness_from_NTU(ntu, cr, subtype="crossflow, mixed Cmax")
    assert result == close(expected)


@pytest.mark.parametrize("ntu, cr", [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (1.0, 1.0)])
def test_crossflow_mixed_cmin(ntu, cr):
    # 1 - exp(-(1/Cr){1 - exp(-Cr NTU)})
    expected = 1.0 - np.exp(-(1.0 - np.exp(-cr * ntu)) / cr)
    result = effectiveness_from_NTU(ntu, cr, subtype="crossflow, mixed Cmin")
    assert result == close(expected)


def test_oil_steam_rating_example():
    # Cmin = 0.725*1900 = 1377.5; Cmax = 5.2*1860 = 9672
    # NTU = 275*10.82/1377.5 = 2.160073; Cr = 0.142421; eff = 0.831218
    ntu = 275 * 10.82 / 1377.5
    cr = 1377.5 / 9672.0
    result = effectiveness_from_NTU(ntu, cr, subtype="crossflow, mixed Cmax")
    assert result == pytest.approx(0.831218036142, rel=1e-9)


@pytest.mark.parametrize("subtype", ["boiler", "condenser"])
@pytest.mark.parametrize("ntu", [0.2, 1.0, 5.0])
def test_boiler_condenser(subtype, ntu):
    # Cr = 0: 1 - exp(-NTU), giving 0.181269, 0.632121, 0.993262
    expected = 1.0 - np.exp(-ntu)
    assert effectiveness_from_NTU(ntu, 0.0, subtype=subtype) == close(expected)


@pytest.mark.parametrize("subtype", ["counterflow", "parallel"])
def test_zero_capacity_ratio_simple_arrangements(subtype):
    # 1 - exp(-2) = 0.864665
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == close(1.0 - np.exp(-2.0))


# LOOKS WRONG: the approximate unmixed crossflow equation has exp[Cr NTU^0.78] - 1, expected exp[-Cr NTU^0.78] - 1, because as printed the effectiveness is negative for positive NTU and Cr.
# LOOKS WRONG: the multiple-shell equation raises the first bracketed ratio to the power 2, expected the power n, because the number of shells must appear in both places (2 is right only for n = 2).

# WORDING: "at a specified heat capacity rate" should be "at a specified heat capacity rate ratio".
