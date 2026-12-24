import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU

CASES = [(0.5, 0.25), (1.0, 0.5), (5.0, 0.7), (2.0, 0.99)]


def check(actual, expected, rel=1e-10):
    assert actual == pytest.approx(expected, rel=rel, abs=1e-12)


def shell_one(NTU, Cr):
    # e1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1 + Cr**2)
    return 2 / (1 + Cr + s * (1 + np.exp(-NTU * s)) / (1 - np.exp(-NTU * s)))


def crossflow_exact(NTU, Cr):
    # e = 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2)
    #     * int_0^{2*NTU*sqrt(Cr)} (1 + NTU - v^2/(4*Cr*NTU))
    #       * exp(-v^2/(4*Cr*NTU)) * v * I0(v) dv
    # The integral is evaluated by 200-point Gauss-Legendre quadrature.
    x, w = np.polynomial.legendre.leggauss(200)
    upper = 2 * NTU * np.sqrt(Cr)
    v = 0.5 * upper * (x + 1)
    t = v**2 / (4 * Cr * NTU)
    integral = 0.5 * upper * np.sum(w * (1 + NTU - t) * np.exp(-t) * v * np.i0(v))
    return 1 / Cr - np.exp(-Cr * NTU) / (2 * (Cr * NTU)**2) * integral


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_parallel(NTU, Cr):
    # (1 - exp(-NTU*(1 + Cr)))/(1 + Cr)
    expected = (1 - np.exp(-NTU * (1 + Cr))) / (1 + Cr)
    check(effectiveness_from_NTU(NTU, Cr, subtype='parallel'), expected)


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_counterflow(NTU, Cr):
    # (1 - exp(-NTU*(1 - Cr)))/(1 - Cr*exp(-NTU*(1 - Cr)))
    expected = (1 - np.exp(-NTU * (1 - Cr))) / (1 - Cr * np.exp(-NTU * (1 - Cr)))
    check(effectiveness_from_NTU(NTU, Cr, subtype='counterflow'), expected)


def test_default_subtype_is_counterflow():
    # (1 - exp(-5*0.3))/(1 - 0.7*exp(-5*0.3))
    expected = (1 - np.exp(-1.5)) / (1 - 0.7 * np.exp(-1.5))
    check(effectiveness_from_NTU(5.0, 0.7), expected)


@pytest.mark.parametrize("NTU", [0.1, 1.0, 5.0, 20.0])
def test_counterflow_balanced(NTU):
    # NTU/(1 + NTU)
    check(effectiveness_from_NTU(NTU, 1.0, subtype='counterflow'), NTU / (1 + NTU))


@pytest.mark.parametrize("NTU,Cr", CASES + [(3.0, 1.0)])
def test_shell_and_tube_one_shell(NTU, Cr):
    # e = e1(NTU, Cr), see shell_one
    check(effectiveness_from_NTU(NTU, Cr, subtype='S&T'), shell_one(NTU, Cr))
    check(effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=1),
          shell_one(NTU, Cr))


@pytest.mark.parametrize("NTU,Cr", CASES)
def test_shell_and_tube_two_shells(NTU, Cr):
    # e1 uses NTU/2; r = (1 - e1*Cr)/(1 - e1); e = (r^2 - 1)/(r^2 - Cr)
    e1 = shell_one(NTU / 2, Cr)
    r = (1 - e1 * Cr) / (1 - e1)
    expected = (r**2 - 1) / (r**2 - Cr)
    check(effectiveness_from_NTU(NTU, Cr, subtype='S&T', n_shell_tube=2), expected)


def test_shell_and_tube_two_shells_balanced():
    # Limit Cr -> 1 of (r^2 - 1)/(r^2 - Cr):
    # r - 1 = e1*(1 - Cr)/(1 - e1), so e -> 2*e1/(1 + e1), e1 at NTU/2 = 1.5
    e1 = shell_one(1.5, 1.0)
    expected = 2 * e1 / (1 + e1)
    check(effectiveness_from_NTU(3.0, 1.0, subtype='S&T', n_shell_tube=2), expected)


@pytest.mark.parametrize("NTU,Cr", CASES + [(1.0, 1.0)])
def test_crossflow_unmixed_exact(NTU, Cr):
    # documented integral equation, see crossflow_exact
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow'),
          crossflow_exact(NTU, Cr), rel=1e-7)


@pytest.mark.parametrize("NTU,Cr", CASES + [(3.0, 1.0)])
def test_crossflow_mixed_cmax(NTU, Cr):
    # (1/Cr)*(1 - exp(-Cr*(1 - exp(-NTU))))
    expected = (1 / Cr) * (1 - np.exp(-Cr * (1 - np.exp(-NTU))))
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmax'), expected)


@pytest.mark.parametrize("NTU,Cr", CASES + [(3.0, 1.0)])
def test_crossflow_mixed_cmin(NTU, Cr):
    # 1 - exp(-(1/Cr)*(1 - exp(-Cr*NTU)))
    expected = 1 - np.exp(-(1 / Cr) * (1 - np.exp(-Cr * NTU)))
    check(effectiveness_from_NTU(NTU, Cr, subtype='crossflow, mixed Cmin'), expected)


@pytest.mark.parametrize("subtype", [
    'counterflow', 'parallel', 'crossflow', 'crossflow approximate',
    'crossflow, mixed Cmin', 'crossflow, mixed Cmax', 'boiler', 'condenser',
    'S&T'])
@pytest.mark.parametrize("NTU", [0.2, 2.0, 5.0])
def test_zero_capacity_ratio(subtype, NTU):
    # Cr = 0: 1 - exp(-NTU) for every arrangement
    check(effectiveness_from_NTU(NTU, 0.0, subtype=subtype), 1 - np.exp(-NTU))

# NOT SETTLED: The approximate unmixed crossflow equation has exp[+Cr*NTU^0.78], which gives negative effectiveness; I expect 1 - exp[(1/Cr)*NTU^0.22*(exp(-Cr*NTU^0.78) - 1)], so can you confirm and correct the documentation?
# NOT SETTLED: The multi-shell equation raises the first ratio to the power 2 but the second to n; I expect n in both (as needed to approach counterflow for many shells), so can you confirm? Only n = 1 and 2 are tested.
# NOT SETTLED: For subtype 'boiler' or 'condenser' with a nonzero Cr, should the function ignore Cr and return 1 - exp(-NTU), or reject the input?
