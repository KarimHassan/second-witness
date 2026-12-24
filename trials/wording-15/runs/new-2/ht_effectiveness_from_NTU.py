import numpy as np
import pytest

from ht.hx import effectiveness_from_NTU

REL = 1e-9


def one_shell(NTU, Cr):
    # e1 = 2 / {1 + Cr + s*(1 + exp(-NTU*s))/(1 - exp(-NTU*s))}, s = sqrt(1 + Cr^2)
    s = np.sqrt(1.0 + Cr**2)
    x = np.exp(-NTU * s)
    return 2.0 / (1.0 + Cr + s * (1.0 + x) / (1.0 - x))


def exact_crossflow(NTU, Cr):
    # Documented integral, evaluated by Gauss-Legendre quadrature on [0, 2*NTU*sqrt(Cr)]
    nodes, weights = np.polynomial.legendre.leggauss(200)
    upper = 2.0 * NTU * np.sqrt(Cr)
    v = 0.5 * upper * (nodes + 1.0)
    t = v**2 / (4.0 * Cr * NTU)
    integral = 0.5 * upper * np.sum(weights * (1.0 + NTU - t) * np.exp(-t) * v * np.i0(v))
    return 1.0 / Cr - np.exp(-Cr * NTU) / (2.0 * (Cr * NTU) ** 2) * integral


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.1, 0.9), (5.0, 0.7), (1.0, 1.0)])
def test_parallel(NTU, Cr):
    # (1 - exp(-NTU*(1+Cr)))/(1+Cr); for (2, 0.5): (1 - 0.049787)/1.5 = 0.633475
    expected = (1.0 - np.exp(-NTU * (1.0 + Cr))) / (1.0 + Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype="parallel")
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.1, 0.9), (5.0, 0.7)])
def test_counterflow(NTU, Cr):
    # (1 - exp(-NTU*(1-Cr)))/(1 - Cr*exp(-NTU*(1-Cr)));
    # for (2, 0.5): 0.632121/(1 - 0.183940) = 0.774600
    x = np.exp(-NTU * (1.0 - Cr))
    expected = (1.0 - x) / (1.0 - Cr * x)
    result = effectiveness_from_NTU(NTU, Cr, subtype="counterflow")
    assert result == pytest.approx(expected, rel=REL)


def test_counterflow_balanced():
    # Cr = 1: NTU/(1+NTU) = 3/4 = 0.75
    result = effectiveness_from_NTU(3.0, 1.0, subtype="counterflow")
    assert result == pytest.approx(0.75, rel=REL)


def test_default_subtype_is_counterflow():
    # 0.632121/(1 - 0.5*0.367879) = 0.774600
    expected = (1.0 - np.exp(-1.0)) / (1.0 - 0.5 * np.exp(-1.0))
    assert effectiveness_from_NTU(2.0, 0.5) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.3, 0.9), (5.0, 0.7), (1.5, 1.0)])
def test_shell_and_tube_one_shell(NTU, Cr):
    # for (2, 0.5): s = 1.118034, 2/(1.5 + 1.118034*1.239335) = 0.693092
    result = effectiveness_from_NTU(NTU, Cr, subtype="S&T")
    assert result == pytest.approx(one_shell(NTU, Cr), rel=REL)


@pytest.mark.parametrize("NTU,Cr,n", [(6.0, 0.5, 3), (4.0, 0.8, 2), (5.0, 0.7, 50)])
def test_shell_and_tube_series(NTU, Cr, n):
    # Each shell has NTU/n. r = (1 - e1*Cr)/(1 - e1); e = (r^n - 1)/(r^n - Cr)
    # The exponent is n (Incropera Eq. 11.31b), so that n shells are respected.
    # for (6, 0.5, 3): e1 = 0.693092, r = 2.12915, r^3 = 9.6522,
    # e = 8.6522/9.1522 = 0.94537
    e1 = one_shell(NTU / n, Cr)
    r = (1.0 - e1 * Cr) / (1.0 - e1)
    expected = (r**n - 1.0) / (r**n - Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype="S&T", n_shell_tube=n)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.5, 0.9), (5.0, 0.7), (1.0, 1.0)])
def test_crossflow_exact(NTU, Cr):
    # 1/Cr - exp(-Cr*NTU)/(2*(Cr*NTU)^2) * integral (see exact_crossflow)
    result = effectiveness_from_NTU(NTU, Cr, subtype="crossflow")
    assert result == pytest.approx(exact_crossflow(NTU, Cr), rel=1e-7)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.5, 0.9), (5.0, 0.7)])
def test_crossflow_approximate(NTU, Cr):
    # 1 - exp[(1/Cr)*NTU^0.22*(exp(-Cr*NTU^0.78) - 1)] (Incropera Eq. 11.32)
    # for (2, 0.5): 2*1.164734*(0.423770 - 1) = -1.342310; 1 - 0.261242 = 0.738758
    expected = 1.0 - np.exp(NTU**0.22 / Cr * (np.exp(-Cr * NTU**0.78) - 1.0))
    result = effectiveness_from_NTU(NTU, Cr, subtype="crossflow approximate")
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.5, 0.9), (5.0, 0.7)])
def test_crossflow_mixed_cmax(NTU, Cr):
    # (1/Cr)*(1 - exp(-Cr*(1 - exp(-NTU))))
    # for (2, 0.5): 2*(1 - exp(-0.432332)) = 0.702013
    expected = (1.0 - np.exp(-Cr * (1.0 - np.exp(-NTU)))) / Cr
    result = effectiveness_from_NTU(NTU, Cr, subtype="crossflow, mixed Cmax")
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("NTU,Cr", [(2.0, 0.5), (0.5, 0.9), (5.0, 0.7)])
def test_crossflow_mixed_cmin(NTU, Cr):
    # 1 - exp(-(1/Cr)*(1 - exp(-Cr*NTU)))
    # for (2, 0.5): 1 - exp(-1.264241) = 0.717547
    expected = 1.0 - np.exp(-(1.0 - np.exp(-Cr * NTU)) / Cr)
    result = effectiveness_from_NTU(NTU, Cr, subtype="crossflow, mixed Cmin")
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("subtype", ["boiler", "condenser"])
def test_phase_change(subtype):
    # 1 - exp(-2) = 0.864665
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(1.0 - np.exp(-2.0), rel=REL)


@pytest.mark.parametrize("subtype", ["counterflow", "parallel"])
def test_zero_capacity_ratio(subtype):
    # Cr = 0: 1 - exp(-2) = 0.864665 for any arrangement
    result = effectiveness_from_NTU(2.0, 0.0, subtype=subtype)
    assert result == pytest.approx(1.0 - np.exp(-2.0), rel=REL)


# LOOKS WRONG: The approximate unmixed crossflow equation has exp[+Cr*NTU^0.78], but it should be exp[-Cr*NTU^0.78]; as written the effectiveness is negative for positive NTU and Cr.
# LOOKS WRONG: The multi-shell equation raises the first bracketed ratio to the power 2, but it should be the power n, matching the denominator; as written it is wrong whenever n is not 2.

# WORDING: "at a specified heat capacity rate" should read "at a specified heat capacity rate ratio".
