import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def forward_unmixed(NTU1, R1):
    # Nusselt series for single-pass crossflow with both fluids unmixed:
    # P1 = 1/(R1*NTU1) * sum_{n>=0} g_n(NTU1) * g_n(R1*NTU1)
    # g_n(y) = 1 - exp(-y) * sum_{m=0}^{n} y^m/m!
    def g(y):
        terms = [1.0]
        for m in range(1, 60):
            terms.append(terms[-1] * y / m)
        return 1.0 - np.exp(-y) * np.cumsum(terms)

    return float(np.sum(g(NTU1) * g(R1 * NTU1)) / (R1 * NTU1))


def forward_mixed_both(NTU1, R1):
    # 1/P1 = 1/(1 - exp(-NTU1)) + R1/(1 - exp(-R1*NTU1)) - 1/NTU1
    inv = (1.0 / (1.0 - np.exp(-NTU1))
           + R1 / (1.0 - np.exp(-R1 * NTU1))
           - 1.0 / NTU1)
    return float(1.0 / inv)


def test_counterflow_R_below_one():
    # -1/(0.5-1) * ln((0.25-1)/(0.5-1)) = 2*ln(1.5) = 0.8109302162
    result = NTU_from_P_basic(0.5, 0.5, subtype='counterflow')
    assert result == pytest.approx(2.0 * np.log(1.5), rel=1e-12)


def test_counterflow_R_above_one():
    # -1/(2-1) * ln((0.8-1)/(0.4-1)) = -ln(1/3) = 1.0986122887
    result = NTU_from_P_basic(0.4, 2.0, subtype='counterflow')
    assert result == pytest.approx(np.log(3.0), rel=1e-12)


def test_counterflow_balanced_limit():
    # limit R1 -> 1: NTU1 = P1/(1-P1) = 0.75/0.25 = 3
    result = NTU_from_P_basic(0.75, 1.0, subtype='counterflow')
    assert result == pytest.approx(3.0, rel=1e-9)


def test_counterflow_docstring_example():
    # -1/(0.1-1) * ln((0.0975-1)/(0.975-1)) = ln(36.1)/0.9 = 3.98476985
    result = NTU_from_P_basic(0.975, 0.1, subtype='counterflow')
    assert result == pytest.approx(np.log(36.1) / 0.9, rel=1e-10)


def test_parallel_R_below_one():
    # 1/1.5 * ln(-1/(0.4*1.5 - 1)) = ln(2.5)/1.5 = 0.6108604879
    result = NTU_from_P_basic(0.4, 0.5, subtype='parallel')
    assert result == pytest.approx(np.log(2.5) / 1.5, rel=1e-12)


def test_parallel_R_above_one():
    # 1/3 * ln(-1/(0.25*3 - 1)) = ln(4)/3 = 0.4620981204
    result = NTU_from_P_basic(0.25, 2.0, subtype='parallel')
    assert result == pytest.approx(np.log(4.0) / 3.0, rel=1e-12)


def test_parallel_unreachable_effectiveness_raises():
    # 0.99*1.1 - 1 = 0.089 > 0, so the logarithm argument is negative
    with pytest.raises(ValueError):
        NTU_from_P_basic(0.99, 0.1, subtype='parallel')


@pytest.mark.parametrize('P1, R1, expected', [
    # -1/0.5 * ln(1 + 0.5*ln(0.5)) = -2*ln(0.6534264) = 0.8511
    (0.5, 0.5, -2.0 * np.log(1.0 + 0.5 * np.log(0.5))),
    # -1/2 * ln(1 + 2*ln(0.7)) = -0.5*ln(0.2866501) = 0.6247
    (0.3, 2.0, -0.5 * np.log(1.0 + 2.0 * np.log(0.7))),
])
def test_crossflow_mixed_1(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('P1, R1, expected', [
    # -ln(1 + ln(1 - 0.25)/0.5) = -ln(0.4246359) = 0.8565
    (0.5, 0.5, -np.log(1.0 + np.log(0.75) / 0.5)),
    # -ln(1 + ln(1 - 0.6)/2) = -ln(0.5418546) = 0.6128
    (0.3, 2.0, -np.log(1.0 + np.log(0.4) / 2.0)),
])
def test_crossflow_mixed_2(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 2')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('NTU1, R1', [
    # P1 = 1/(2*1.5819767 - 1) = 0.462117
    (1.0, 1.0),
    # P1 = 1/(1.5819767 + 0.5/0.3934693 - 1) = 0.539746
    (1.0, 0.5),
    # P1 = 1/(2.5414941 + 2/0.6321206 - 2) = 0.26987
    (0.5, 2.0),
])
def test_crossflow_both_mixed_round_trip(NTU1, R1):
    # NTU1 values lie below the maximum of P1(NTU1), on the rising branch
    P1 = forward_mixed_both(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1&2')
    assert result == pytest.approx(NTU1, rel=1e-6)


@pytest.mark.parametrize('NTU1, R1', [
    # series terms for (1, 1): 0.39958 + 0.06982 + 0.00645 + 0.00036
    # + 0.00001 gives P1 = 0.4762
    (1.0, 1.0),
    # P1 is evaluated from the same series for the cases below
    (2.0, 0.5),
    (0.5, 2.0),
    (3.0, 0.8),
])
def test_crossflow_unmixed_round_trip(NTU1, R1):
    P1 = forward_unmixed(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, subtype='crossflow')
    assert result == pytest.approx(NTU1, rel=1e-6)


def test_default_subtype_is_unmixed_crossflow():
    # series at NTU1 = 1, R1 = 1 gives P1 = 0.4762
    P1 = forward_unmixed(1.0, 1.0)
    assert NTU_from_P_basic(P1, 1.0) == pytest.approx(1.0, rel=1e-6)


# NOT SETTLED: 'crossflow approximate' is an accepted subtype but no equation is given for it; which approximation, with which exponents, should it invert?

# WORDING: "subtype : float" should be "subtype : str".
# WORDING: "a bounded solver is first use" should be "a bounded solver is first used".
