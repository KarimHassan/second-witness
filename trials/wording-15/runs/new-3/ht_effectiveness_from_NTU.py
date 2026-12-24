import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def close(value, rel=1e-9):
    return pytest.approx(value, rel=rel, abs=1e-12)


def parallel(N, C):
    return (1 - np.exp(-N*(1 + C)))/(1 + C)


def counterflow(N, C):
    if C == 1:
        return N/(1 + N)
    x = np.exp(-N*(1 - C))
    return (1 - x)/(1 - C*x)


def one_shell(N, C):
    s = np.sqrt(1 + C**2)
    x = np.exp(-N*s)
    return 2/(1 + C + s*(1 + x)/(1 - x))


def shells(N, C, n):
    # Each shell has NTU/n. Series relation uses the exponent n throughout.
    e1 = one_shell(N/n, C)
    r = ((1 - e1*C)/(1 - e1))**n
    return (r - 1)/(r - C)


def approximate_crossflow(N, C):
    # Incropera eq. 11.32: the inner exponential has a negative argument
    return 1 - np.exp(N**0.22*(np.exp(-C*N**0.78) - 1)/C)


def exact_crossflow(N, C):
    # Triboix integral evaluated by Gauss-Legendre quadrature
    x, w = np.polynomial.legendre.leggauss(200)
    upper = 2*N*np.sqrt(C)
    v = 0.5*upper*(x + 1)
    t = v**2/(4*C*N)
    integral = 0.5*upper*np.sum(w*(1 + N - t)*np.exp(-t)*v*np.i0(v))
    return 1/C - np.exp(-C*N)/(2*(C*N)**2)*integral


def mixed_cmax(N, C):
    return (1 - np.exp(-C*(1 - np.exp(-N))))/C


def mixed_cmin(N, C):
    return 1 - np.exp(-(1 - np.exp(-C*N))/C)


CASES = [(0.1, 0.2), (0.5, 0.9), (1.0, 1.0), (2.0, 0.5), (5.0, 0.7), (3.0, 0.05)]


def test_parallel_hand_value():
    # (1 - exp(-2*1.5))/1.5 = (1 - 0.049787)/1.5 = 0.633475
    result = effectiveness_from_NTU(2, 0.5, subtype='parallel')
    assert result == pytest.approx(0.633475, abs=2e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_parallel_equation(N, C):
    # (1 - exp(-N(1+C)))/(1+C)
    result = effectiveness_from_NTU(N, C, subtype='parallel')
    assert result == close(parallel(N, C))


def test_counterflow_hand_value():
    # x = exp(-2*0.5) = 0.367879; (1 - x)/(1 - 0.5x) = 0.632121/0.816060 = 0.774600
    result = effectiveness_from_NTU(2, 0.5, subtype='counterflow')
    assert result == pytest.approx(0.774600, abs=2e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_counterflow_equation(N, C):
    # (1 - x)/(1 - Cx), x = exp(-N(1-C)); N/(1+N) when C = 1
    result = effectiveness_from_NTU(N, C, subtype='counterflow')
    assert result == close(counterflow(N, C))


def test_counterflow_balanced():
    # 3/(1 + 3) = 0.75
    assert effectiveness_from_NTU(3, 1, subtype='counterflow') == close(0.75)


def test_default_subtype_is_counterflow():
    # same arithmetic as the counterflow hand value: 0.774600
    assert effectiveness_from_NTU(2, 0.5) == close(counterflow(2, 0.5))


def test_one_shell_hand_value():
    # s = 1.118034, x = exp(-2s) = 0.106878, (1+x)/(1-x) = 1.239336
    # 2/(1.5 + 1.118034*1.239336) = 2/2.885620 = 0.693092
    result = effectiveness_from_NTU(2, 0.5, subtype='S&T')
    assert result == pytest.approx(0.693092, abs=3e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_one_shell_equation(N, C):
    # 2/(1 + C + s(1+x)/(1-x)), s = sqrt(1+C^2), x = exp(-N s)
    result = effectiveness_from_NTU(N, C, subtype='S&T', n_shell_tube=1)
    assert result == close(one_shell(N, C))


def test_two_shells_hand_value():
    # e1(NTU=2) = 0.693092; (1 - 0.346546)/0.306908 = 2.129153
    # squared = 4.533293; 3.533293/4.033293 = 0.876032
    result = effectiveness_from_NTU(4, 0.5, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(0.876032, abs=5e-6)


def test_three_shells_hand_value():
    # e1(NTU=2) = 0.693092; 2.129153^3 = 9.652074
    # 8.652074/9.152074 = 0.945368
    result = effectiveness_from_NTU(6, 0.5, subtype='S&T', n_shell_tube=3)
    assert result == pytest.approx(0.945368, abs=5e-6)


@pytest.mark.parametrize('n', [2, 3, 5, 10])
@pytest.mark.parametrize('N,C', [(0.5, 0.9), (2.0, 0.5), (5.0, 0.7)])
def test_shells_in_series_equation(N, C, n):
    # (r - 1)/(r - C), r = ((1 - e1 C)/(1 - e1))^n, e1 at N/n
    result = effectiveness_from_NTU(N, C, subtype='S&T', n_shell_tube=n)
    assert result == close(shells(N, C, n))


def test_shells_in_series_balanced_limit():
    # limit C -> 1: n e1/(1 + (n-1) e1), e1 at N/n = 1
    e1 = one_shell(1.0, 1.0)
    result = effectiveness_from_NTU(3, 1.0, subtype='S&T', n_shell_tube=3)
    assert result == close(3*e1/(1 + 2*e1))


def test_approximate_crossflow_hand_value():
    # 2^0.22 = 1.164734, 2^0.78 = 1.717131, exp(-0.858565) = 0.423770
    # 1.164734*(0.423770 - 1)/0.5 = -1.342310; 1 - exp(-1.342310) = 0.738758
    result = effectiveness_from_NTU(2, 0.5, subtype='crossflow approximate')
    assert result == pytest.approx(0.738758, abs=5e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_approximate_crossflow_equation(N, C):
    # 1 - exp((1/C) N^0.22 (exp(-C N^0.78) - 1))
    result = effectiveness_from_NTU(N, C, subtype='crossflow approximate')
    assert result == close(approximate_crossflow(N, C))


@pytest.mark.parametrize('N,C', CASES)
def test_exact_crossflow_equation(N, C):
    # 1/C - exp(-C N)/(2 (C N)^2) * integral from 0 to 2N sqrt(C)
    result = effectiveness_from_NTU(N, C, subtype='crossflow')
    assert result == close(exact_crossflow(N, C), rel=1e-7)


def test_mixed_cmax_hand_value():
    # 0.5*(1 - exp(-2)) = 0.432332; (1 - exp(-0.432332))/0.5 = 0.702012
    result = effectiveness_from_NTU(2, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(0.702012, abs=3e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_mixed_cmax_equation(N, C):
    # (1/C)(1 - exp(-C(1 - exp(-N))))
    result = effectiveness_from_NTU(N, C, subtype='crossflow, mixed Cmax')
    assert result == close(mixed_cmax(N, C))


def test_mixed_cmin_hand_value():
    # (1 - exp(-1))/0.5 = 1.264241; 1 - exp(-1.264241) = 0.717547
    result = effectiveness_from_NTU(2, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(0.717547, abs=3e-6)


@pytest.mark.parametrize('N,C', CASES)
def test_mixed_cmin_equation(N, C):
    # 1 - exp(-(1 - exp(-C N))/C)
    result = effectiveness_from_NTU(N, C, subtype='crossflow, mixed Cmin')
    assert result == close(mixed_cmin(N, C))


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_phase_change(subtype):
    # 1 - exp(-2) = 0.864665
    result = effectiveness_from_NTU(2, 0, subtype=subtype)
    assert result == close(1 - np.exp(-2))


@pytest.mark.parametrize('subtype', [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665 for every arrangement
    result = effectiveness_from_NTU(2, 0, subtype=subtype)
    assert result == close(1 - np.exp(-2))


@pytest.mark.parametrize('kwargs,expected', [
    # (1 - exp(-8.5))/1.7 = 0.999797/1.7 = 0.588116
    ({'subtype': 'parallel'}, 0.5881156068417585),
    # Triboix integral at N = 5, C = 0.7
    ({'subtype': 'crossflow'}, 0.84448217997),
    # 0.776870/(1 - 0.7*0.223130) = 0.920671
    ({'subtype': 'counterflow'}, 0.920670368605),
    # 2/(1.7 + 1.220656*1.004481) = 0.683498
    ({'subtype': 'S&T'}, 0.683497704431),
    # 50 shells of NTU = 0.1 each
    ({'subtype': 'S&T', 'n_shell_tube': 50}, 0.920505870278),
])
def test_documented_examples(kwargs, expected):
    assert effectiveness_from_NTU(5, 0.7, **kwargs) == close(expected)


def test_documented_rating_example():
    # N = 275*10.82/1377.5 = 2.160073, C = 1377.5/9672 = 0.142421
    # (1 - exp(-C(1 - exp(-N))))/C = 0.831218
    result = effectiveness_from_NTU(275*10.82/1377.5, 1377.5/9672.0,
                                    subtype='crossflow, mixed Cmax')
    assert result == close(0.831218036142)

# LOOKS WRONG: the approximate unmixed crossflow equation has exp[C_r NTU^0.78], expected exp[-C_r NTU^0.78], because as printed the effectiveness is negative for positive NTU and Cr.
# LOOKS WRONG: the multi-shell equation raises the numerator ratio to the power 2, expected the power n as in the denominator, because as printed it is only right for two shells.
