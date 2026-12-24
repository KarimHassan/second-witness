import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def close(value, expected, rel=1e-9):
    assert value == pytest.approx(expected, rel=rel, abs=1e-12)


def shell_one(ntu, cr):
    # eps1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1 + cr**2)
    e = np.exp(-ntu*s)
    return 2/(1 + cr + s*(1 + e)/(1 - e))


def crossflow_integral(ntu, cr):
    # Documented integral, evaluated by Gauss-Legendre quadrature:
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2) * int_0^{2*NTU*sqrt(Cr)}
    #     (1 + NTU - v^2/(4*Cr*NTU)) * exp(-v^2/(4*Cr*NTU)) * v * I0(v) dv
    x, w = np.polynomial.legendre.leggauss(200)
    upper = 2*ntu*np.sqrt(cr)
    v = 0.5*upper*(x + 1)
    t = v**2/(4*cr*ntu)
    integral = 0.5*upper*np.sum(w*(1 + ntu - t)*np.exp(-t)*v*np.i0(v))
    return 1/cr - np.exp(-cr*ntu)/(2*(cr*ntu)**2)*integral


def test_parallel():
    # (1 - exp(-2*1.5))/1.5 = 0.950213/1.5 = 0.633475
    expected = (1 - np.exp(-3.0))/1.5
    close(effectiveness_from_NTU(2.0, 0.5, subtype='parallel'), expected)


def test_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    expected = (1 - np.exp(-1.0))/(1 - 0.5*np.exp(-1.0))
    close(effectiveness_from_NTU(2.0, 0.5, subtype='counterflow'), expected)


def test_default_subtype_is_counterflow():
    # same arithmetic as counterflow: 0.632121/0.816060 = 0.774600
    expected = (1 - np.exp(-1.0))/(1 - 0.5*np.exp(-1.0))
    close(effectiveness_from_NTU(2.0, 0.5), expected)


def test_counterflow_balanced():
    # NTU/(1 + NTU) = 3/4 = 0.75
    close(effectiveness_from_NTU(3.0, 1.0, subtype='counterflow'), 0.75)


def test_shell_and_tube_one_shell():
    # s = 1.118034, exp(-2s) = 0.106878
    # 2/(1.5 + 1.118034*1.106878/0.893122) = 2/2.885620 = 0.693092
    expected = shell_one(2.0, 0.5)
    close(effectiveness_from_NTU(2.0, 0.5, subtype='S&T'), expected)
    close(effectiveness_from_NTU(2.0, 0.5, subtype='S&T', n_shell_tube=1), expected)


@pytest.mark.parametrize('n', [2, 3, 5])
def test_shell_and_tube_multiple_shells(n):
    # Each shell has NTU/n = 2, so eps1 = 0.693092 (see one-shell test)
    # r = (1 - eps1*0.5)/(1 - eps1) = 0.653454/0.306908 = 2.129153
    # eps = (r^n - 1)/(r^n - 0.5), exponent n as in Bergman
    # n = 2: 3.533293/4.033293 = 0.876032
    e1 = shell_one(2.0, 0.5)
    r = (1 - e1*0.5)/(1 - e1)
    expected = (r**n - 1)/(r**n - 0.5)
    result = effectiveness_from_NTU(2.0*n, 0.5, subtype='S&T', n_shell_tube=n)
    close(result, expected)


def test_shell_and_tube_multiple_shells_balanced():
    # Limit Cr -> 1 of the multi-shell equation: n*eps1/(1 + (n - 1)*eps1)
    # eps1(NTU=1.5, Cr=1) = 0.526393; 2*0.526393/1.526393 = 0.689722
    e1 = shell_one(1.5, 1.0)
    expected = 2*e1/(1 + e1)
    result = effectiveness_from_NTU(3.0, 1.0, subtype='S&T', n_shell_tube=2)
    close(result, expected)


@pytest.mark.parametrize('ntu,cr', [(0.5, 0.3), (2.0, 0.5), (3.0, 1.0), (5.0, 0.7)])
def test_crossflow_unmixed_exact(ntu, cr):
    # expected value is the documented integral (arithmetic in crossflow_integral)
    expected = crossflow_integral(ntu, cr)
    result = effectiveness_from_NTU(ntu, cr, subtype='crossflow')
    close(result, expected, rel=1e-7)


def test_crossflow_approximate():
    # 2^0.22 = 1.16473, 2^0.78 = 1.71713
    # 1 - exp((1/0.5)*1.16473*(exp(-0.5*1.71713) - 1)) = about 0.7388
    # inner exponent is negative, as in Bergman
    expected = 1 - np.exp((1/0.5)*2.0**0.22*(np.exp(-0.5*2.0**0.78) - 1))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow approximate')
    close(result, expected)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - exp(-0.432332)) = 0.702013
    expected = (1/0.5)*(1 - np.exp(-0.5*(1 - np.exp(-2.0))))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    close(result, expected)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1/0.5)*(1 - exp(-0.5*2))) = 1 - exp(-1.264241) = 0.717547
    expected = 1 - np.exp(-(1/0.5)*(1 - np.exp(-1.0)))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    close(result, expected)


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_boiler_condenser(subtype):
    # 1 - exp(-2) = 0.864665
    close(effectiveness_from_NTU(2.0, 0.0, subtype=subtype), 1 - np.exp(-2.0))


@pytest.mark.parametrize('subtype', [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665 for every arrangement
    close(effectiveness_from_NTU(2.0, 0.0, subtype=subtype), 1 - np.exp(-2.0))


@pytest.mark.parametrize('kwargs,expected', [
    # (1 - exp(-8.5))/1.7 = 0.5881156
    ({'subtype': 'parallel'}, 0.5881156068417585),
    # documented example of the exact crossflow integral
    ({'subtype': 'crossflow'}, 0.84448217997),
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.920670
    ({'subtype': 'counterflow'}, 0.920670368605),
    # 2/(1.7 + 1.220656*1.004482) = 0.683498
    ({'subtype': 'S&T'}, 0.683497704431),
    # documented 50-shell example, just below counterflow 0.920670
    ({'subtype': 'S&T', 'n_shell_tube': 50}, 0.920505870278),
])
def test_documented_examples(kwargs, expected):
    close(effectiveness_from_NTU(5, 0.7, **kwargs), expected)


def test_documented_rating_example():
    # Cmin = 0.725*1900 = 1377.5, Cmax = 5.2*1860 = 9672
    # NTU = 275*10.82/1377.5 = 2.160073, Cr = 1377.5/9672 = 0.142421
    # documented effectiveness = 0.831218036142
    result = effectiveness_from_NTU(275*10.82/1377.5, 1377.5/9672.0,
                                    subtype='crossflow, mixed Cmax')
    close(result, 0.831218036142)

# LOOKS WRONG: the multi-shell equation raises the first bracketed ratio to the power 2, but I expect the power n in both places, as in Bergman, because a fixed 2 is inconsistent with n shells and with the stated approach to counterflow as n grows.
# LOOKS WRONG: the approximate unmixed crossflow equation has exp[+Cr*NTU^0.78], but I expect exp[-Cr*NTU^0.78], as in Bergman, because the positive sign makes the outer exponent positive and the effectiveness negative.
