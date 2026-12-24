import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


POINTS = [(0.3, 0.2), (1.0, 0.5), (2.0, 0.9), (5.0, 0.7)]


def parallel(N, C):
    # (1 - exp[-N(1+C)]) / (1+C)
    return (1 - np.exp(-N*(1 + C)))/(1 + C)


def counterflow(N, C):
    # (1 - exp[-N(1-C)]) / (1 - C exp[-N(1-C)])
    e = np.exp(-N*(1 - C))
    return (1 - e)/(1 - C*e)


def one_shell(N, C):
    # 2 / {1 + C + sqrt(1+C^2) (1+exp[-N sqrt(1+C^2)])/(1-exp[-N sqrt(1+C^2)])}
    s = np.sqrt(1 + C**2)
    e = np.exp(-N*s)
    return 2/(1 + C + s*(1 + e)/(1 - e))


def multi_shell(N, C, n):
    # e1 uses N/n per shell; r = (1 - e1 C)/(1 - e1)
    # eff = (r^n - 1)/(r^n - C)   (exponent n, Bergman et al.)
    e1 = one_shell(N/n, C)
    r = (1 - e1*C)/(1 - e1)
    return (r**n - 1)/(r**n - C)


def crossflow_exact(N, C):
    # 1/C - exp(-C N)/(2 (C N)^2) * integral from 0 to 2 N sqrt(C) of
    # (1 + N - v^2/(4 C N)) exp(-v^2/(4 C N)) v I0(v) dv
    # Evaluated by Gauss-Legendre quadrature (smooth integrand)
    x, w = np.polynomial.legendre.leggauss(100)
    upper = 2*N*np.sqrt(C)
    v = 0.5*upper*(x + 1)
    t = v**2/(4*C*N)
    integral = 0.5*upper*np.sum(w*(1 + N - t)*np.exp(-t)*v*np.i0(v))
    return 1/C - np.exp(-C*N)/(2*(C*N)**2)*integral


@pytest.mark.parametrize("N,C", POINTS)
def test_parallel(N, C):
    # (1 - exp[-N(1+C)])/(1+C)
    assert effectiveness_from_NTU(N, C, subtype='parallel') == pytest.approx(parallel(N, C), rel=1e-9)


@pytest.mark.parametrize("N,C", POINTS)
def test_counterflow(N, C):
    # (1 - exp[-N(1-C)])/(1 - C exp[-N(1-C)])
    assert effectiveness_from_NTU(N, C, subtype='counterflow') == pytest.approx(counterflow(N, C), rel=1e-9)


@pytest.mark.parametrize("N", [0.3, 1.0, 4.0])
def test_counterflow_balanced(N):
    # C = 1: N/(1+N)
    assert effectiveness_from_NTU(N, 1.0, subtype='counterflow') == pytest.approx(N/(1 + N), rel=1e-9)


def test_default_subtype_is_counterflow():
    # N=2, C=0.5: e^-1 = 0.3678794; (1-0.3678794)/(1-0.1839397) = 0.774600
    expected = (1 - np.exp(-1.0))/(1 - 0.5*np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("N,C", POINTS)
def test_one_shell_default(N, C):
    # one-shell TEMA E equation
    assert effectiveness_from_NTU(N, C, subtype='S&T') == pytest.approx(one_shell(N, C), rel=1e-9)


@pytest.mark.parametrize("N,C", POINTS)
def test_one_shell_explicit(N, C):
    # n = 1 gives e1: (r - 1)/(r - C) = e1
    result = effectiveness_from_NTU(N, C, subtype='S&T', n_shell_tube=1)
    assert result == pytest.approx(one_shell(N, C), rel=1e-9)


@pytest.mark.parametrize("n", [2, 3, 6])
@pytest.mark.parametrize("N,C", POINTS)
def test_multiple_shells(N, C, n):
    # (r^n - 1)/(r^n - C), with e1 evaluated at N/n
    result = effectiveness_from_NTU(N, C, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(multi_shell(N, C, n), rel=1e-9)


@pytest.mark.parametrize("n", [2, 4])
def test_multiple_shells_balanced_limit(n):
    # limit C -> 1 of (r^n - 1)/(r^n - C) is n e1/(1 + (n-1) e1)
    e1 = one_shell(3.0/n, 1.0)
    expected = n*e1/(1 + (n - 1)*e1)
    result = effectiveness_from_NTU(3.0, 1.0, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("N,C", POINTS + [(1.0, 1.0), (3.0, 1.0)])
def test_crossflow_exact(N, C):
    # Triboix integral expression
    result = effectiveness_from_NTU(N, C, subtype='crossflow')
    assert result == pytest.approx(crossflow_exact(N, C), rel=1e-7)


@pytest.mark.parametrize("N,C", POINTS + [(1.0, 1.0)])
def test_crossflow_approximate(N, C):
    # 1 - exp[(1/C) N^0.22 {exp(-C N^0.78) - 1}]  (Bergman et al.)
    expected = 1 - np.exp(N**0.22/C*(np.exp(-C*N**0.78) - 1))
    result = effectiveness_from_NTU(N, C, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("N,C", POINTS + [(2.0, 1.0)])
def test_crossflow_mixed_cmax(N, C):
    # (1/C)(1 - exp{-C [1 - exp(-N)]})
    expected = (1 - np.exp(-C*(1 - np.exp(-N))))/C
    result = effectiveness_from_NTU(N, C, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("N,C", POINTS + [(2.0, 1.0)])
def test_crossflow_mixed_cmin(N, C):
    # 1 - exp(-(1/C){1 - exp[-C N]})
    expected = 1 - np.exp(-(1 - np.exp(-C*N))/C)
    result = effectiveness_from_NTU(N, C, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("subtype", ['boiler', 'condenser'])
@pytest.mark.parametrize("N", [0.1, 1.0, 5.0])
def test_boiler_condenser(subtype, N):
    # C = 0: 1 - exp(-N)
    assert effectiveness_from_NTU(N, 0.0, subtype=subtype) == pytest.approx(1 - np.exp(-N), rel=1e-9)


@pytest.mark.parametrize("subtype", ['counterflow', 'parallel', 'crossflow',
                                     'crossflow approximate',
                                     'crossflow, mixed Cmin',
                                     'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # C = 0, any arrangement: 1 - exp(-2) = 0.8646647
    assert effectiveness_from_NTU(2.0, 0.0, subtype=subtype) == pytest.approx(1 - np.exp(-2.0), rel=1e-9)


def test_documented_rating_example():
    # Cmin = 0.725*1900 = 1377.5; Cmax = 5.2*1860 = 9672
    # N = 275*10.82/1377.5; C = 1377.5/9672
    N = 275*10.82/1377.5
    C = 1377.5/9672.0
    # (1/C)(1 - exp{-C[1 - exp(-N)]}) = 0.831218...
    expected = (1 - np.exp(-C*(1 - np.exp(-N))))/C
    result = effectiveness_from_NTU(N, C, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-9)
    assert result == pytest.approx(0.831218036142, rel=1e-9)


# LOOKS WRONG: the approximate unmixed crossflow equation has exp[C_r NTU^0.78], expected exp[-C_r NTU^0.78] (Bergman et al.), since the printed sign gives negative effectiveness.
# LOOKS WRONG: the multi-shell numerator has ((1-e1*Cr)/(1-e1))^2 - 1, expected exponent n as in the denominator, since otherwise it does not reduce to e1 at n=1 or approach counterflow for many shells.
# LOOKS WRONG: the multi-shell equation is given for all Cr, expected a separate Cr = 1 case n*e1/(1+(n-1)*e1), since the printed form is 0/0 there.

# WORDING: "at a specified heat capacity rate" should read "at a specified heat capacity rate ratio".
# WORDING: in the subtype list, "'crossflow' 'crossflow approximate'" lacks a comma between the two names.
