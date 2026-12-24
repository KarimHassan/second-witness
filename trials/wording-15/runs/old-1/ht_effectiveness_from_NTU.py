import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def check(result, expected, rel=1e-9):
    assert result == pytest.approx(expected, rel=rel, abs=1e-12)


def shell_one(NTU, Cr):
    # eps1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1 + Cr**2)
    return 2 / (1 + Cr + s * (1 + np.exp(-NTU * s)) / (1 - np.exp(-NTU * s)))


def unmixed_series(NTU, Cr):
    # Series form of the exact unmixed-unmixed crossflow solution:
    # eps = 1/(Cr*NTU) * sum_n P(n+1, NTU) * P(n+1, Cr*NTU),
    # where P(n+1, x) = 1 - exp(-x) * sum_{k=0..n} x^k/k!
    a, b = NTU, Cr * NTU
    term_a, term_b = np.exp(-a), np.exp(-b)
    cdf_a, cdf_b = term_a, term_b
    total = 0.0
    for n in range(150):
        total += (1 - cdf_a) * (1 - cdf_b)
        term_a *= a / (n + 1)
        term_b *= b / (n + 1)
        cdf_a += term_a
        cdf_b += term_b
    return total / b


def test_parallel_example():
    # (1 - exp(-5*1.7))/1.7 = (1 - 0.000203468)/1.7 = 0.588115607
    check(effectiveness_from_NTU(5, 0.7, subtype='parallel'),
          (1 - np.exp(-8.5)) / 1.7)


def test_parallel_balanced():
    # (1 - exp(-1*2))/2 = 0.432332358
    check(effectiveness_from_NTU(1, 1, subtype='parallel'),
          (1 - np.exp(-2.0)) / 2)


def test_counterflow_example():
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.77686984/0.84380889 = 0.920670
    check(effectiveness_from_NTU(5, 0.7, subtype='counterflow'),
          (1 - np.exp(-1.5)) / (1 - 0.7 * np.exp(-1.5)))


def test_counterflow_is_default():
    # (1 - exp(-2*0.5))/(1 - 0.5*exp(-1)) = 0.63212056/0.81606028 = 0.774600
    check(effectiveness_from_NTU(2, 0.5),
          (1 - np.exp(-1.0)) / (1 - 0.5 * np.exp(-1.0)))


@pytest.mark.parametrize('NTU', [0.1, 1.0, 5.0])
def test_counterflow_balanced(NTU):
    # Cr = 1: eps = NTU/(1 + NTU)
    check(effectiveness_from_NTU(NTU, 1, subtype='counterflow'), NTU / (1 + NTU))


@pytest.mark.parametrize('NTU, Cr', [(5, 0.7), (1, 1.0), (0.5, 0.25)])
def test_shell_and_tube_one_shell(NTU, Cr):
    # one shell: eps = eps1(NTU, Cr); for (5, 0.7) this is 2/2.926126 = 0.683498
    check(effectiveness_from_NTU(NTU, Cr, subtype='S&T'), shell_one(NTU, Cr))


@pytest.mark.parametrize('NTU, Cr, n', [(5, 0.7, 2), (5, 0.7, 3), (3, 0.4, 4),
                                        (5, 0.7, 50)])
def test_shell_and_tube_series(NTU, Cr, n):
    # NTU1 = NTU/n; r = (1 - eps1*Cr)/(1 - eps1)
    # eps = (r^n - 1)/(r^n - Cr)   (exponent n in both brackets)
    e1 = shell_one(NTU / n, Cr)
    r = (1 - e1 * Cr) / (1 - e1)
    check(effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=n),
          (r**n - 1) / (r**n - Cr))


def test_shell_and_tube_series_balanced():
    # limit Cr -> 1 of the series formula: eps = n*eps1/(1 + (n - 1)*eps1)
    e1 = shell_one(1.0, 1.0)  # NTU1 = 2/2
    check(effectiveness_from_NTU(2, 1, subtype='S&T', n_shell_tube=2),
          2 * e1 / (1 + e1))


@pytest.mark.parametrize('NTU, Cr', [(5, 0.7), (1, 1.0), (0.5, 0.25), (3, 0.5),
                                     (10, 1.0)])
def test_crossflow_unmixed_exact(NTU, Cr):
    # expected from the infinite series, an independent form of the integral
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow'),
          unmixed_series(NTU, Cr), rel=1e-7)


@pytest.mark.parametrize('NTU, Cr', [(5, 0.7), (1, 1.0), (2, 0.5)])
def test_crossflow_approximate(NTU, Cr):
    # eps = 1 - exp[(1/Cr) * NTU^0.22 * (exp(-Cr*NTU^0.78) - 1)]
    # e.g. (1, 1): 1 - exp(exp(-1) - 1) = 1 - exp(-0.632121) = 0.468536
    expected = 1 - np.exp(NTU**0.22 * (np.exp(-Cr * NTU**0.78) - 1) / Cr)
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow approximate'), expected)


def test_crossflow_mixed_cmax():
    # (1/0.7)*(1 - exp(-0.7*(1 - exp(-5))))
    check(effectiveness_from_NTU(5, 0.7, subtype='crossflow, mixed Cmax'),
          (1 - np.exp(-0.7 * (1 - np.exp(-5.0)))) / 0.7)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1/0.7)*(1 - exp(-0.7*5)))
    check(effectiveness_from_NTU(5, 0.7, subtype='crossflow, mixed Cmin'),
          1 - np.exp(-(1 - np.exp(-3.5)) / 0.7))


@pytest.mark.parametrize('subtype', ['boiler', 'condenser', 'counterflow',
                                     'parallel'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: eps = 1 - exp(-2) = 0.864664717
    check(effectiveness_from_NTU(2, 0, subtype=subtype), 1 - np.exp(-2.0))


def test_holman_example():
    # Cmin = 0.725*1900 = 1377.5; Cmax = 5.2*1860 = 9672
    # Cr = 1377.5/9672; NTU = 275*10.82/1377.5 = 2975.5/1377.5 = 2.160073
    Cr = 1377.5 / 9672.0
    NTU = 2975.5 / 1377.5
    expected = (1 - np.exp(-Cr * (1 - np.exp(-NTU)))) / Cr  # about 0.831218
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax'), expected)


# LOOKS WRONG: the approximate unmixed crossflow equation has exp[+Cr*NTU^0.78], I would expect exp[-Cr*NTU^0.78], because as written the outer exponent is positive and the effectiveness is negative (Incropera has the minus sign).
# LOOKS WRONG: the multi-shell equation squares the ratio in the numerator, I would expect the exponent n in both numerator and denominator, because the square is only right for n = 2 and does not tend to counterflow as n grows.
