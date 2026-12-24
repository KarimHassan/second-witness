import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU


def shell_one(NTU, Cr):
    s = np.sqrt(1.0 + Cr**2)
    e = np.exp(-NTU*s)
    return 2.0/(1.0 + Cr + s*(1.0 + e)/(1.0 - e))


def shell_many(NTU, Cr, n):
    e1 = shell_one(NTU/n, Cr)
    r = (1.0 - e1*Cr)/(1.0 - e1)
    return (r**n - 1.0)/(r**n - Cr)


def crossflow_exact(NTU, Cr):
    # Documented integral, evaluated by Gauss-Legendre quadrature
    x, w = np.polynomial.legendre.leggauss(100)
    upper = 2.0*NTU*np.sqrt(Cr)
    v = 0.5*upper*(x + 1.0)
    t = v**2/(4.0*Cr*NTU)
    integral = 0.5*upper*np.sum(w*(1.0 + NTU - t)*np.exp(-t)*v*np.i0(v))
    return 1.0/Cr - np.exp(-Cr*NTU)/(2.0*(Cr*NTU)**2)*integral


def test_parallel():
    # (1 - exp(-2*1.5))/1.5 = 0.950213/1.5 = 0.633475
    expected = (1.0 - np.exp(-3.0))/1.5
    assert effectiveness_from_NTU(2.0, 0.5, subtype='parallel') == pytest.approx(expected, rel=1e-10)


def test_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.632121/0.816060 = 0.774600
    expected = (1.0 - np.exp(-1.0))/(1.0 - 0.5*np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5, subtype='counterflow') == pytest.approx(expected, rel=1e-10)


def test_default_subtype_is_counterflow():
    # (1 - exp(-1))/(1 - 0.5*exp(-1)) = 0.774600
    expected = (1.0 - np.exp(-1.0))/(1.0 - 0.5*np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced():
    # NTU/(1 + NTU) = 3/4 = 0.75
    assert effectiveness_from_NTU(3.0, 1.0, subtype='counterflow') == pytest.approx(0.75, rel=1e-10)


def test_shell_and_tube_one_shell():
    # s = sqrt(1.25) = 1.118034; exp(-2s) = 0.106878
    # 2/(1.5 + 1.118034*1.106878/0.893122) = 2/2.885619 = 0.693092
    expected = shell_one(2.0, 0.5)
    assert effectiveness_from_NTU(2.0, 0.5, subtype='S&T') == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_two_shells():
    # NTU per shell = 2, e1 = 0.693092; r = 0.653454/0.306908 = 2.129153
    # (r**2 - 1)/(r**2 - 0.5) = 3.533292/4.033292 = 0.876031
    expected = shell_many(4.0, 0.5, 2)
    result = effectiveness_from_NTU(4.0, 0.5, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=1e-10)


def test_shell_and_tube_three_shells():
    # NTU per shell = 2, r = 2.129153, r**3 = 9.652073
    # (r**3 - 1)/(r**3 - 0.5) = 8.652073/9.152073 = 0.945368
    expected = shell_many(6.0, 0.5, 3)
    result = effectiveness_from_NTU(6.0, 0.5, subtype='S&T', n_shell_tube=3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmax():
    # (1/0.5)*(1 - exp(-0.5*(1 - exp(-2)))) = 2*(1 - 0.648994) = 0.702012
    expected = (1.0 - np.exp(-0.5*(1.0 - np.exp(-2.0))))/0.5
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_mixed_cmin():
    # 1 - exp(-(1 - exp(-1))/0.5) = 1 - exp(-1.264241) = 0.717545
    expected = 1.0 - np.exp(-(1.0 - np.exp(-1.0))/0.5)
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=1e-10)


def test_crossflow_approximate():
    # Cited form (inner exponent negative):
    # 1 - exp((1/0.5)*2**0.22*(exp(-0.5*2**0.78) - 1))
    # = 1 - exp(2*1.164734*(0.423770 - 1)) = 1 - exp(-1.342310) = 0.738758
    expected = 1.0 - np.exp(2.0*2.0**0.22*(np.exp(-0.5*2.0**0.78) - 1.0))
    result = effectiveness_from_NTU(2.0, 0.5, subtype='crossflow approximate')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('NTU,Cr', [(0.5, 0.25), (2.0, 0.5), (3.0, 1.0), (5.0, 0.7)])
def test_crossflow_exact(NTU, Cr):
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)**2) * integral, as documented
    expected = crossflow_exact(NTU, Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize('subtype', ['boiler', 'condenser'])
def test_boiler_condenser(subtype):
    # 1 - exp(-1.5) = 0.776870
    expected = 1.0 - np.exp(-1.5)
    assert effectiveness_from_NTU(1.5, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('subtype', ['counterflow', 'parallel', 'crossflow',
                                     'crossflow approximate',
                                     'crossflow, mixed Cmin',
                                     'crossflow, mixed Cmax', 'S&T'])
def test_zero_capacity_ratio(subtype):
    # Documented for every arrangement: 1 - exp(-1.5) = 0.776870
    expected = 1.0 - np.exp(-1.5)
    assert effectiveness_from_NTU(1.5, 0.0, subtype=subtype) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('subtype,n,expected', [
    ('parallel', None, 0.5881156068417585),  # (1 - exp(-8.5))/1.7
    ('counterflow', None, 0.920670368605),  # 0.776870/(1 - 0.7*0.223130)
    ('crossflow', None, 0.84448217997),  # documented example
    ('S&T', None, 0.683497704431),  # 2/2.926126
    ('S&T', 50, 0.920505870278),  # documented example, 50 shells
])
def test_documented_examples(subtype, n, expected):
    result = effectiveness_from_NTU(5.0, 0.7, subtype=subtype, n_shell_tube=n)
    assert result == pytest.approx(expected, rel=1e-9)


# LOOKS WRONG: the approximate unmixed crossflow equation has {exp[C_r NTU^0.78] - 1}; expected {exp[-C_r NTU^0.78] - 1}, because as written the outer exponent is positive and the effectiveness is negative.
# LOOKS WRONG: the multi-shell equation raises the numerator ratio to the power 2; expected power n, as in the denominator, otherwise it is only right for two shells and does not approach counterflow as the documentation says.
