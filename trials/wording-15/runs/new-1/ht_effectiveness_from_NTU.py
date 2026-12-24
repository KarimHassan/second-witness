import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def eps_shell(NTU, Cr):
    # One shell pass, 2n tube passes, from the documented equation
    s = np.sqrt(1.0 + Cr**2)
    x = np.exp(-NTU*s)
    return 2.0/(1.0 + Cr + s*(1.0 + x)/(1.0 - x))


def eps_crossflow_integral(NTU, Cr):
    # Documented Triboix integral, evaluated by Gauss-Legendre quadrature
    nodes, weights = np.polynomial.legendre.leggauss(100)
    upper = 2.0*NTU*np.sqrt(Cr)
    v = 0.5*upper*(nodes + 1.0)
    t = v**2/(4.0*Cr*NTU)
    f = (1.0 + NTU - t)*np.exp(-t)*v*np.i0(v)
    integral = 0.5*upper*np.sum(weights*f)
    return 1.0/Cr - np.exp(-Cr*NTU)/(2.0*(Cr*NTU)**2)*integral


@pytest.mark.parametrize("NTU, Cr, expected", [
    # (1 - exp(-2*1.5))/1.5 = 0.950212932/1.5 = 0.633475
    (2.0, 0.5, (1.0 - np.exp(-3.0))/1.5),
    # (1 - exp(-5*1.7))/1.7 = 0.999796532/1.7 = 0.588116
    (5.0, 0.7, (1.0 - np.exp(-8.5))/1.7),
    # (1 - exp(-0.1*2))/2 = 0.181269247/2 = 0.090635
    (0.1, 1.0, (1.0 - np.exp(-0.2))/2.0),
])
def test_parallel(NTU, Cr, expected):
    result = effectiveness_from_NTU(NTU, Cr, subtype='parallel')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU, Cr, expected", [
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    (2.0, 0.5, (1.0 - np.exp(-1.0))/(1.0 - 0.5*np.exp(-1.0))),
    # (1 - exp(-1.5))/(1 - 0.7*exp(-1.5)) = 0.776870/0.843809 = 0.920670
    (5.0, 0.7, (1.0 - np.exp(-1.5))/(1.0 - 0.7*np.exp(-1.5))),
    # Cr = 1: 3/(1 + 3) = 0.75
    (3.0, 1.0, 0.75),
])
def test_counterflow(NTU, Cr, expected):
    result = effectiveness_from_NTU(NTU, Cr, subtype='counterflow')
    assert result == pytest.approx(expected, rel=1e-10)


def test_default_subtype_is_counterflow():
    # Cr = 1: 4/(1 + 4) = 0.8
    assert effectiveness_from_NTU(4.0, 1.0) == pytest.approx(0.8, rel=1e-10)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - 0.648993) = 0.702013
    expected = 2.0*(1.0 - np.exp(-0.5*(1.0 - np.exp(-2.0))))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1/0.5)*(1 - exp(-0.5*2))) = 1 - exp(-1.264241) = 0.717547
    expected = 1.0 - np.exp(-2.0*(1.0 - np.exp(-1.0)))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU, Cr", [(2.0, 0.5), (5.0, 0.7), (0.5, 1.0)])
def test_crossflow_approximate(NTU, Cr):
    # Incropera Eq. 11.32, with the negative inner exponent:
    # 1 - exp((1/Cr)*NTU**0.22*(exp(-Cr*NTU**0.78) - 1))
    # NTU=2, Cr=0.5: 1 - exp(2*1.164734*(0.423770 - 1)) = 0.738758
    expected = 1.0 - np.exp(NTU**0.22*(np.exp(-Cr*NTU**0.78) - 1.0)/Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU, Cr", [(0.5, 0.5), (2.0, 0.5), (5.0, 0.7), (3.0, 1.0)])
def test_crossflow_exact(NTU, Cr):
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)**2) * integral (see helper)
    expected = eps_crossflow_integral(NTU, Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(expected, rel=1e-7)


def test_crossflow_exact_documented_example():
    # Documented value for NTU=5, Cr=0.7
    result = effectiveness_from_NTU(5.0, 0.7, subtype='crossflow')
    assert result == pytest.approx(0.84448217997, rel=1e-9)


@pytest.mark.parametrize("n_shell_tube", [None, 1])
def test_shell_and_tube_one_shell(n_shell_tube):
    # s = sqrt(1.25) = 1.118034; x = exp(-2*s) = 0.106878
    # 2/(1.5 + s*1.106878/0.893122) = 2/2.885620 = 0.693092
    result = effectiveness_from_NTU(2.0, 0.5, subtype='S&T', n_shell_tube=n_shell_tube)
    assert result == pytest.approx(eps_shell(2.0, 0.5), rel=1e-10)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_shell_and_tube_multiple_shells(n):
    # Each shell has NTU/n = 2, so eps1 = 0.693092
    # r = (1 - 0.5*eps1)/(1 - eps1) = 2.129153
    # eps = (r**n - 1)/(r**n - 0.5)  (Incropera Eq. 11.31)
    # n=2: 3.533292/4.033292 = 0.876031; n=3: about 0.9454
    e1 = eps_shell(2.0, 0.5)
    r = (1.0 - 0.5*e1)/(1.0 - e1)
    expected = (r**n - 1.0)/(r**n - 0.5)
    result = effectiveness_from_NTU(2.0*n, 0.5, subtype='S&T', n_shell_tube=n)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("subtype", [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'boiler',
    'condenser', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665 for every arrangement
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(1.0 - np.exp(-2.0), rel=1e-9)


def test_documented_rating_example():
    # NTU = 275*10.82/1377.5 = 2.160073; Cr = 1377.5/9672 = 0.142421
    # eps = (1 - exp(-Cr*(1 - exp(-NTU))))/Cr = 0.831218
    result = effectiveness_from_NTU(275*10.82/1377.5, 1377.5/9672.0,
                                    subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(0.831218036142, rel=1e-9)


# LOOKS WRONG: approximate unmixed crossflow is given with exp[+Cr NTU^0.78] - 1, expected exp[-Cr NTU^0.78] - 1, because the stated sign makes effectiveness negative and contradicts Incropera.
# LOOKS WRONG: the multiple-shell equation raises the numerator ratio to the power 2, expected power n as in the denominator, because the stated form is only right for n = 2.

# WORDING: "at a specified heat capacity rate" should be "at a specified heat capacity rate ratio".
