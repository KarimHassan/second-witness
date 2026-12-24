import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def crossflow_unmixed_series(NTU, Cr):
    # Classical series solution for crossflow with both fluids unmixed:
    # eps = 1/(Cr*NTU) * sum_{n>=0} P(n+1, NTU) * P(n+1, Cr*NTU)
    # P(n+1, x) = 1 - exp(-x) * sum_{k=0}^{n} x^k/k!
    def p_values(x, terms=80):
        term = np.exp(-x)
        cumulative = term
        values = []
        for n in range(terms):
            values.append(1.0 - cumulative)
            term *= x / (n + 1)
            cumulative += term
        return np.array(values)

    return np.sum(p_values(NTU) * p_values(Cr * NTU)) / (Cr * NTU)


def shell_one(NTU, Cr):
    # eps1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1 + Cr**2)
    return 2 / (1 + Cr + s * (1 + np.exp(-NTU * s)) / (1 - np.exp(-NTU * s)))


def test_parallel():
    # (1 - exp(-2*1.5))/1.5 = (1 - 0.049787)/1.5 = 0.633475
    expected = (1 - np.exp(-3.0)) / 1.5
    result = effectiveness_from_NTU(2.0, 0.5, subtype='parallel')
    assert result == pytest.approx(expected, rel=1e-10)


def test_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    expected = (1 - np.exp(-1.0)) / (1 - 0.5 * np.exp(-1.0))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='counterflow')
    assert result == pytest.approx(expected, rel=1e-10)


def test_counterflow_is_default():
    # same case as above: 0.774600
    expected = (1 - np.exp(-1.0)) / (1 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced():
    # NTU/(1 + NTU) = 3/4 = 0.75
    result = effectiveness_from_NTU(3.0, 1.0, subtype='counterflow')
    assert result == pytest.approx(0.75, rel=1e-10)


def test_shell_and_tube_one_shell():
    # s = 1.118034, exp(-2s) = 0.106878
    # 2/(1.5 + 1.118034*1.106878/0.893122) = 2/2.885620 = 0.693092
    expected = shell_one(2.0, 0.5)
    result = effectiveness_from_NTU(2.0, 0.5, subtype='S&T')
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_two_shells():
    # NTU1 = 4/2 = 2, eps1 = 0.693092
    # X = (1 - 0.5*eps1)/(1 - eps1) = 2.12915
    # (X^2 - 1)/(X^2 - 0.5) = 3.53329/4.03329 = 0.87603
    e1 = shell_one(2.0, 0.5)
    X = (1 - 0.5 * e1) / (1 - e1)
    expected = (X**2 - 1) / (X**2 - 0.5)
    result = effectiveness_from_NTU(4.0, 0.5, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_three_shells():
    # Series-shell relation from the cited texts uses exponent n in both places
    # NTU1 = 6/3 = 2, X = 2.12915, X^3 = 9.6520
    # (X^3 - 1)/(X^3 - 0.5) = 8.6520/9.1520 = 0.94537
    e1 = shell_one(2.0, 0.5)
    X = (1 - 0.5 * e1) / (1 - e1)
    expected = (X**3 - 1) / (X**3 - 0.5)
    result = effectiveness_from_NTU(6.0, 0.5, subtype='S&T', n_shell_tube=3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - 0.648994) = 0.702012
    expected = (1 - np.exp(-0.5 * (1 - np.exp(-2.0)))) / 0.5
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1 - exp(-1))/0.5) = 1 - exp(-1.264241) = 0.717547
    expected = 1 - np.exp(-(1 - np.exp(-1.0)) / 0.5)
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_approximate():
    # Cited form (Bergman et al.) has exp(-Cr*NTU^0.78) inside the braces
    # 1 - exp((1/0.5) * 2^0.22 * (exp(-0.5*2^0.78) - 1))
    # = 1 - exp(2 * 1.16473 * (-0.57623)) = about 0.7388
    expected = 1 - np.exp((1 / 0.5) * 2.0**0.22 * (np.exp(-0.5 * 2.0**0.78) - 1))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('NTU, Cr', [(0.5, 0.25), (2.0, 0.5), (5.0, 0.7), (3.0, 1.0)])
def test_crossflow_exact_matches_series(NTU, Cr):
    # expected = 1/(Cr*NTU) * sum P(n+1, NTU)*P(n+1, Cr*NTU)
    expected = crossflow_unmixed_series(NTU, Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_boiler_condenser(subtype):
    # 1 - exp(-2) = 0.864665
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(1 - np.exp(-2.0), rel=1e-10)


@pytest.mark.parametrize('subtype', ['counterflow', 'parallel', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(1 - np.exp(-2.0), rel=1e-10)


@pytest.mark.parametrize('kwargs, expected', [
    # (1 - exp(-8.5))/1.7 = 0.588116
    ({'subtype': 'parallel'}, 0.5881156068417585),
    # documented example, checked by the series test above
    ({'subtype': 'crossflow'}, 0.84448217997),
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.920670
    ({'subtype': 'counterflow'}, 0.920670368605),
    # 2/(1.7 + 1.220656*1.004481) = 0.683498
    ({'subtype': 'S&T'}, 0.683497704431),
    # documented example, 50 shells, just below counterflow 0.920670
    ({'subtype': 'S&T', 'n_shell_tube': 50}, 0.920505870278),
])
def test_documented_examples(kwargs, expected):
    result = effectiveness_from_NTU(NTU=5, Cr=0.7, **kwargs)
    assert result == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: approximate unmixed crossflow is given with exp[+Cr*NTU^0.78], expected exp[-Cr*NTU^0.78], because the stated form gives negative effectiveness and disagrees with Bergman et al.
# LOOKS WRONG: the multi-shell equation has exponent 2 in the numerator, expected n as in the denominator, because the cited series-shell relation is (X^n - 1)/(X^n - Cr) and exponent 2 is only right for n = 2.
