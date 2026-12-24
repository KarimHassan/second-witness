import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def shell_one(NTU, Cr):
    # e1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1.0 + Cr**2)
    x = np.exp(-NTU * s)
    return 2.0 / (1.0 + Cr + s * (1.0 + x) / (1.0 - x))


def shell_series(NTU, Cr, n):
    # Each shell has NTU/n.
    # r = (1 - e1*Cr)/(1 - e1); e = (r^n - 1)/(r^n - Cr)
    e1 = shell_one(NTU / n, Cr)
    r = (1.0 - e1 * Cr) / (1.0 - e1)
    return (r**n - 1.0) / (r**n - Cr)


def crossflow_exact(NTU, Cr):
    # e = 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2) * integral from 0 to 2*NTU*sqrt(Cr) of
    #     (1 + NTU - v^2/(4 Cr NTU)) * exp(-v^2/(4 Cr NTU)) * v * I0(v) dv
    # The integral is evaluated by Gauss-Legendre quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(100)
    upper = 2.0 * NTU * np.sqrt(Cr)
    v = 0.5 * upper * (nodes + 1.0)
    t = v**2 / (4.0 * Cr * NTU)
    integral = 0.5 * upper * np.sum(weights * (1.0 + NTU - t) * np.exp(-t) * v * np.i0(v))
    return 1.0 / Cr - np.exp(-Cr * NTU) / (2.0 * (Cr * NTU)**2) * integral


def test_parallel():
    # (1 - exp(-2*1.5))/1.5 = (1 - 0.049787)/1.5 = 0.633475
    expected = (1.0 - np.exp(-3.0)) / 1.5
    assert effectiveness_from_NTU(2.0, 0.5, subtype='parallel') == pytest.approx(expected, rel=1e-10)


def test_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.7746
    expected = (1.0 - np.exp(-1.0)) / (1.0 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5, subtype='counterflow') == pytest.approx(expected, rel=1e-10)


def test_default_subtype_is_counterflow():
    # Same arithmetic as counterflow: 0.632121/0.816060 = 0.7746
    expected = (1.0 - np.exp(-1.0)) / (1.0 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced():
    # NTU/(1 + NTU) = 3/4 = 0.75
    assert effectiveness_from_NTU(3.0, 1.0, subtype='counterflow') == pytest.approx(0.75, rel=1e-10)


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_boiler_condenser(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665
    expected = 1.0 - np.exp(-2.0)
    assert effectiveness_from_NTU(2.0, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('subtype', ['counterflow', 'parallel', 'crossflow',
                                     'crossflow approximate', 'crossflow, mixed Cmin',
                                     'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Documented for every arrangement: 1 - exp(-2) = 0.864665
    expected = 1.0 - np.exp(-2.0)
    assert effectiveness_from_NTU(2.0, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-8)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - exp(-0.432332)) = 0.7020
    expected = 2.0 * (1.0 - np.exp(-0.5 * (1.0 - np.exp(-2.0))))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1/0.5)*(1 - exp(-0.5*2))) = 1 - exp(-1.264241) = 0.7175
    expected = 1.0 - np.exp(-2.0 * (1.0 - np.exp(-1.0)))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_approximate():
    # Source form (Bergman et al.), with a negative inner exponent:
    # 1 - exp((1/0.5)*2^0.22*(exp(-0.5*2^0.78) - 1)) = 1 - exp(-1.342) = 0.739
    expected = 1.0 - np.exp(2.0 * 2.0**0.22 * (np.exp(-0.5 * 2.0**0.78) - 1.0))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('NTU,Cr', [(0.5, 0.3), (2.0, 0.5), (5.0, 0.7), (3.0, 1.0)])
def test_crossflow_unmixed_exact(NTU, Cr):
    # Triboix integral, evaluated as described in crossflow_exact
    expected = crossflow_exact(NTU, Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(expected, rel=1e-7)


def test_shell_and_tube_one_shell():
    # s = 1.118034, x = exp(-2.236068) = 0.106878
    # 2/(1.5 + 1.118034*1.106878/0.893122) = 2/2.885620 = 0.6931
    expected = shell_one(2.0, 0.5)
    assert effectiveness_from_NTU(2.0, 0.5, subtype='S&T') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('n', [2, 3, 5])
def test_shell_and_tube_series(n):
    # r = (1 - e1*0.5)/(1 - e1) with e1 at NTU = 4/n; (r^n - 1)/(r^n - 0.5)
    expected = shell_series(4.0, 0.5, n)
    result = effectiveness_from_NTU(4.0, 0.5, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_series_balanced():
    # Limit of the series equation as Cr -> 1: n*e1/(1 + (n - 1)*e1), n = 2, NTU per shell = 1.5
    e1 = shell_one(1.5, 1.0)
    expected = 2.0 * e1 / (1.0 + e1)
    result = effectiveness_from_NTU(3.0, 1.0, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize('kwargs,expected', [
    # (1 - exp(-8.5))/1.7 = 0.999796532/1.7
    ({'subtype': 'parallel'}, 0.5881156068417585),
    # Triboix integral at NTU = 5, Cr = 0.7
    ({'subtype': 'crossflow'}, 0.84448217997),
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.776870/0.843809
    ({'subtype': 'counterflow'}, 0.920670368605),
    # one-shell equation, s = sqrt(1.49)
    ({'subtype': 'S&T'}, 0.683497704431),
    # series equation, 50 shells with NTU = 0.1 each
    ({'subtype': 'S&T', 'n_shell_tube': 50}, 0.920505870278),
])
def test_documented_examples(kwargs, expected):
    assert effectiveness_from_NTU(5.0, 0.7, **kwargs) == pytest.approx(expected, rel=1e-9)


def test_documented_rating_example():
    # Cmin = 0.725*1900 = 1377.5; Cmax = 5.2*1860 = 9672
    # NTU = 275*10.82/1377.5; Cr = 1377.5/9672
    # e = (1/Cr)*(1 - exp(-Cr*(1 - exp(-NTU)))) = 0.831218
    NTU = 275.0 * 10.82 / 1377.5
    Cr = 1377.5 / 9672.0
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(0.831218036142, rel=1e-9)


# LOOKS WRONG: the approximate unmixed crossflow equation has exp[Cr*NTU^0.78] - 1; I expect exp[-Cr*NTU^0.78] - 1 (Bergman et al.), because the stated sign gives negative effectiveness.
# LOOKS WRONG: the multi-shell equation raises the numerator ratio to the power 2 but the denominator ratio to n; I expect n in both, as needed for the stated counterflow limit and the 50-shell example.
# LOOKS WRONG: the multi-shell equation is given with no Cr = 1 case; I expect e = n*e1/(1 + (n - 1)*e1) there, because the stated expression is 0/0.
