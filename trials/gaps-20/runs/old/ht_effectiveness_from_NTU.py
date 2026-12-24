import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU

REL = 1e-9

POINTS = [(0.1, 0.2), (0.5, 0.9), (2.0, 0.5), (5.0, 0.7), (3.0, 1.0)]


def one_shell(NTU, Cr):
    # e1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1.0 + Cr**2)
    x = np.exp(-NTU * s)
    return 2.0 / (1.0 + Cr + s * (1.0 + x) / (1.0 - x))


def crossflow_exact(NTU, Cr):
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2)
    #   * int_0^{2 NTU sqrt(Cr)} (1 + NTU - v^2/(4 Cr NTU))
    #                            * exp(-v^2/(4 Cr NTU)) * v * I0(v) dv
    # Integral evaluated by 200-point Gauss-Legendre quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    upper = 2.0 * NTU * np.sqrt(Cr)
    v = 0.5 * upper * (nodes + 1.0)
    u = v**2 / (4.0 * Cr * NTU)
    f = (1.0 + NTU - u) * np.exp(-u) * v * np.i0(v)
    integral = 0.5 * upper * np.sum(weights * f)
    return 1.0 / Cr - np.exp(-Cr * NTU) / (2.0 * (Cr * NTU) ** 2) * integral


@pytest.mark.parametrize("NTU, Cr", POINTS)
def test_parallel(NTU, Cr):
    # (1 - exp(-NTU*(1 + Cr))) / (1 + Cr)
    expected = (1.0 - np.exp(-NTU * (1.0 + Cr))) / (1.0 + Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='parallel')
    assert result == pytest.approx(expected, rel=REL)


def test_parallel_reference_value():
    # (1 - exp(-5*1.7))/1.7 = (1 - 0.000203468)/1.7 = 0.5881156
    result = effectiveness_from_NTU(5.0, 0.7, subtype='parallel')
    assert result == pytest.approx(0.5881156, abs=1e-6)


@pytest.mark.parametrize("NTU, Cr", [p for p in POINTS if p[1] < 1])
def test_counterflow(NTU, Cr):
    # (1 - exp(-NTU*(1 - Cr))) / (1 - Cr*exp(-NTU*(1 - Cr)))
    x = np.exp(-NTU * (1.0 - Cr))
    expected = (1.0 - x) / (1.0 - Cr * x)
    result = effectiveness_from_NTU(NTU, Cr, subtype='counterflow')
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU", [0.1, 1.0, 5.0, 50.0])
def test_counterflow_balanced(NTU):
    # Cr = 1: NTU/(1 + NTU), e.g. 5/(1 + 5) = 0.8333333
    expected = NTU / (1.0 + NTU)
    result = effectiveness_from_NTU(NTU, 1.0, subtype='counterflow')
    assert result == pytest.approx(expected, rel=REL)


def test_default_subtype_is_counterflow():
    # x = exp(-5*0.3) = 0.2231302; (1 - x)/(1 - 0.7x) = 0.9206704
    result = effectiveness_from_NTU(5.0, 0.7)
    assert result == pytest.approx(0.9206704, abs=1e-6)


@pytest.mark.parametrize("NTU, Cr", POINTS)
def test_one_shell(NTU, Cr):
    # documented one-shell equation, see one_shell()
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T')
    assert result == pytest.approx(one_shell(NTU, Cr), rel=REL)


def test_one_shell_explicit_count():
    # s = sqrt(1.49) = 1.220656; x = exp(-5s) = 0.002235
    # 2/(1.7 + s*(1 + x)/(1 - x)) = 2/2.926124 = 0.683498
    result = effectiveness_from_NTU(5.0, 0.7, subtype='S&T', n_shell_tube=1)
    assert result == pytest.approx(0.683498, abs=1e-5)


@pytest.mark.parametrize("NTU, Cr", [(0.5, 0.9), (2.0, 0.5), (5.0, 0.7)])
def test_two_shells(NTU, Cr):
    # e1 uses NTU/2; r = (1 - e1*Cr)/(1 - e1); (r^2 - 1)/(r^2 - Cr)
    # For NTU=5, Cr=0.7: e1 = 0.657501, r = 1.575914,
    # (2.483505 - 1)/(2.483505 - 0.7) = 0.83179
    e1 = one_shell(NTU / 2.0, Cr)
    r = (1.0 - e1 * Cr) / (1.0 - e1)
    expected = (r**2 - 1.0) / (r**2 - Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU, Cr", POINTS)
def test_crossflow_unmixed_exact(NTU, Cr):
    # documented integral equation, see crossflow_exact()
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow')
    assert result == pytest.approx(crossflow_exact(NTU, Cr), rel=1e-7)


@pytest.mark.parametrize("NTU, Cr", POINTS)
def test_crossflow_mixed_cmax(NTU, Cr):
    # (1/Cr)*(1 - exp(-Cr*(1 - exp(-NTU))))
    # e.g. NTU=2, Cr=0.5: 2*(1 - exp(-0.4323324)) = 0.70202
    expected = (1.0 - np.exp(-Cr * (1.0 - np.exp(-NTU)))) / Cr
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax')
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU, Cr", POINTS)
def test_crossflow_mixed_cmin(NTU, Cr):
    # 1 - exp(-(1/Cr)*(1 - exp(-Cr*NTU)))
    # e.g. NTU=2, Cr=0.5: 1 - exp(-2*0.6321206) = 0.71754
    expected = 1.0 - np.exp(-(1.0 - np.exp(-Cr * NTU)) / Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmin')
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("subtype", [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'boiler', 'condenser',
    'S&T'])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 1 - 0.1353353 = 0.8646647
    expected = 1.0 - np.exp(-2.0)
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(expected, rel=REL)


def test_zero_capacity_ratio_two_shells():
    # Cr = 0: 1 - exp(-2) = 0.8646647
    expected = 1.0 - np.exp(-2.0)
    result = effectiveness_from_NTU(2.0, 0.0, subtype='S&T', n_shell_tube=2)
    assert result == pytest.approx(expected, rel=REL)


# NOT SETTLED: The multi-shell equation raises the ratio to the power 2 in the numerator but n in the denominator; should both be n, as I would expect (only n=2 is tested)?
# NOT SETTLED: The approximate unmixed crossflow equation has exp[+Cr*NTU^0.78], which gives negative effectiveness; should it be 1 - exp[(1/Cr)*NTU^0.22*(exp(-Cr*NTU^0.78) - 1)] (not tested for Cr > 0)?
# NOT SETTLED: With more than one shell and Cr = 1 the equation is 0/0; should the function return the limit n*e1/(1 + (n-1)*e1)?
# NOT SETTLED: For 'boiler' or 'condenser' with a nonzero Cr, should Cr be ignored (returning 1 - exp(-NTU)) or should the call be rejected?
# NOT SETTLED: At NTU = 0 with Cr > 0 the exact crossflow expression divides by zero; should the function return the limit 0?
