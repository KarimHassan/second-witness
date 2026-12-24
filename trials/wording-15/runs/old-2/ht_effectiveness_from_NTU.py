import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def shell_one(ntu, cr):
    # eps1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1.0 + cr**2)
    x = np.exp(-ntu * s)
    return 2.0 / (1.0 + cr + s * (1.0 + x) / (1.0 - x))


def crossflow_exact(ntu, cr):
    # Documented integral, evaluated by Gauss-Legendre quadrature on [0, 2*NTU*sqrt(Cr)]
    nodes, weights = np.polynomial.legendre.leggauss(200)
    upper = 2.0 * ntu * np.sqrt(cr)
    v = 0.5 * upper * (nodes + 1.0)
    t = v**2 / (4.0 * cr * ntu)
    integral = 0.5 * upper * np.sum(weights * (1.0 + ntu - t) * np.exp(-t) * v * np.i0(v))
    return 1.0 / cr - np.exp(-cr * ntu) / (2.0 * (cr * ntu) ** 2) * integral


def test_parallel():
    # (1 - exp(-2*1.5))/1.5 = (1 - 0.049787)/1.5 = 0.633475
    expected = (1.0 - np.exp(-3.0)) / 1.5
    assert effectiveness_from_NTU(2.0, 0.5, subtype='parallel') == pytest.approx(expected, rel=1e-10)


def test_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    expected = (1.0 - np.exp(-1.0)) / (1.0 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5, subtype='counterflow') == pytest.approx(expected, rel=1e-10)


def test_counterflow_is_default():
    # Same case as above: 0.774600
    expected = (1.0 - np.exp(-1.0)) / (1.0 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced():
    # NTU/(1 + NTU) = 3/4 = 0.75
    assert effectiveness_from_NTU(3.0, 1.0, subtype='counterflow') == pytest.approx(0.75, rel=1e-10)


def test_shell_and_tube_one_shell():
    # s = 1.118034, exp(-2s) = 0.106878
    # 2/(1.5 + s*1.106878/0.893122) = 2/2.885620 = 0.693092
    expected = shell_one(2.0, 0.5)
    assert effectiveness_from_NTU(2.0, 0.5, subtype='S&T') == pytest.approx(expected, rel=1e-10)
    assert effectiveness_from_NTU(2.0, 0.5, subtype='S&T', n_shell_tube=1) == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_two_shells():
    # NTU1 = 4/2 = 2, eps1 = 0.693092
    # r = (1 - 0.5*eps1)/(1 - eps1) = 2.129153
    # (r^2 - 1)/(r^2 - 0.5) = 3.533293/4.033293 = 0.876032
    e1 = shell_one(2.0, 0.5)
    r = (1.0 - 0.5 * e1) / (1.0 - e1)
    expected = (r**2 - 1.0) / (r**2 - 0.5)
    result = effectiveness_from_NTU(4.0, 0.5, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_three_shells():
    # Exponent is n in both brackets (Bergman et al.)
    # NTU1 = 6/3 = 2, r = 2.129153, r^3 = 9.652074
    # (r^3 - 1)/(r^3 - 0.5) = 8.652074/9.152074 = 0.945368
    e1 = shell_one(2.0, 0.5)
    r = (1.0 - 0.5 * e1) / (1.0 - e1)
    expected = (r**3 - 1.0) / (r**3 - 0.5)
    result = effectiveness_from_NTU(6.0, 0.5, subtype='S&T', n_shell_tube=3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_balanced_two_shells():
    # Limit of the multi-shell equation as Cr -> 1: n*eps1/(1 + (n-1)*eps1)
    # NTU1 = 2, eps1 = 0.556809; 2*eps1/(1 + eps1) = 0.715321
    e1 = shell_one(2.0, 1.0)
    expected = 2.0 * e1 / (1.0 + e1)
    result = effectiveness_from_NTU(4.0, 1.0, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=1e-8)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - exp(-0.432332)) = 0.702013
    expected = 2.0 * (1.0 - np.exp(-0.5 * (1.0 - np.exp(-2.0))))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1/0.5)*(1 - exp(-0.5*2))) = 1 - exp(-1.264241) = 0.717547
    expected = 1.0 - np.exp(-2.0 * (1.0 - np.exp(-1.0)))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_approximate():
    # Bergman et al. form, with exp(-Cr*NTU^0.78) inside the braces
    # 2^0.22 = 1.164734, 2^0.78 = 1.717131
    # 1 - exp(2*1.164734*(exp(-0.858566) - 1)) = 1 - exp(-1.342309) = 0.738758
    expected = 1.0 - np.exp(2.0 * 2.0**0.22 * (np.exp(-0.5 * 2.0**0.78) - 1.0))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('ntu,cr', [(0.5, 0.25), (2.0, 0.5), (5.0, 0.7), (3.0, 1.0)])
def test_crossflow_exact(ntu, cr):
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2) * integral (see crossflow_exact)
    expected = crossflow_exact(ntu, cr)
    result = effectiveness_from_NTU(ntu, cr, subtype='crossflow')
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_boiler_condenser(subtype):
    # 1 - exp(-2) = 0.864665
    expected = 1.0 - np.exp(-2.0)
    assert effectiveness_from_NTU(2.0, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('subtype', [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665 for every arrangement
    expected = 1.0 - np.exp(-2.0)
    assert effectiveness_from_NTU(2.0, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize('kwargs,expected', [
    # (1 - exp(-8.5))/1.7 = 0.588115
    ({'subtype': 'parallel'}, 0.5881156068417585),
    # documented example of the exact integral
    ({'subtype': 'crossflow'}, 0.84448217997),
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.776870/0.843809 = 0.920670
    ({'subtype': 'counterflow'}, 0.920670368605),
    # 2/(1.7 + 1.220656*1.002235/0.997765) = 0.683498
    ({'subtype': 'S&T'}, 0.683497704431),
    # documented 50-shell example, NTU1 = 0.1
    ({'subtype': 'S&T', 'n_shell_tube': 50}, 0.920505870278),
])
def test_documented_examples(kwargs, expected):
    assert effectiveness_from_NTU(NTU=5, Cr=0.7, **kwargs) == pytest.approx(expected, rel=1e-8)


def test_documented_rating_example():
    # Cmin = 0.725*1900 = 1377.5, Cmax = 5.2*1860 = 9672
    # Cr = 0.142421, NTU = 275*10.82/1377.5 = 2.160073
    # (1 - exp(-Cr*(1 - exp(-NTU))))/Cr = 0.831218
    result = effectiveness_from_NTU(275 * 10.82 / 1377.5, 1377.5 / 9672.0,
                                    subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(0.831218036142, rel=1e-10)


# LOOKS WRONG: the multi-shell equation raises the first bracket to the power 2, I would expect n, because Bergman et al. use n in both brackets and only that tends to counterflow as n grows, as the docstring claims.
# LOOKS WRONG: the approximate unmixed crossflow equation has exp[+Cr*NTU^0.78] - 1, I would expect exp[-Cr*NTU^0.78] - 1, because the stated sign makes the effectiveness negative for positive NTU and Cr.
