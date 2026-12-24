import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def crossflow_unmixed_P1(NTU1, R1):
    # Exact Nusselt/Mason series for single-pass crossflow, both unmixed:
    # P1 = 1/(R1*NTU1) * sum_{n>=0} [1 - exp(-NTU1)*sum_{m<=n} NTU1^m/m!]
    #                             * [1 - exp(-R1*NTU1)*sum_{m<=n} (R1*NTU1)^m/m!]
    a, b = NTU1, R1 * NTU1
    term_a, term_b = np.exp(-a), np.exp(-b)
    cum_a, cum_b = term_a, term_b
    total = 0.0
    for n in range(100):
        total += (1.0 - cum_a) * (1.0 - cum_b)
        term_a *= a / (n + 1)
        term_b *= b / (n + 1)
        cum_a += term_a
        cum_b += term_b
    return total / b


def crossflow_both_mixed_P1(NTU1, R1):
    # 1/P1 = 1/(1-exp(-NTU1)) + R1/(1-exp(-R1*NTU1)) - 1/NTU1
    return 1.0 / (1.0 / (1.0 - np.exp(-NTU1))
                  + R1 / (1.0 - np.exp(-R1 * NTU1))
                  - 1.0 / NTU1)


def crossflow_approximate_P1(NTU1, R1):
    # P1 = 1 - exp[NTU1^0.22/R1 * (exp(-R1*NTU1^0.78) - 1)]
    return 1.0 - np.exp(NTU1**0.22 / R1 * (np.exp(-R1 * NTU1**0.78) - 1.0))


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln[(0.0975 - 1)/(0.975 - 1)]/(0.1 - 1) = ln(36.1)/0.9 = 3.98477
    (0.975, 0.1, np.log(36.1) / 0.9),
    # ln[(0.25 - 1)/(0.5 - 1)]/0.5 = 2*ln(1.5) = 0.81093
    (0.5, 0.5, 2.0 * np.log(1.5)),
    # -ln[(0.8 - 1)/(0.4 - 1)]/(2 - 1) = ln(3) = 1.09861
    (0.4, 2.0, np.log(3.0)),
])
def test_counterflow(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, 'counterflow') == pytest.approx(expected, rel=1e-10)


def test_counterflow_balanced_limit():
    # limit R1 -> 1 of the counterflow equation: P1/(1 - P1) = 0.6/0.4 = 1.5
    assert NTU_from_P_basic(0.6, 1.0, 'counterflow') == pytest.approx(1.5, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # ln[-1/(0.5*1.5 - 1)]/1.5 = ln(4)/1.5 = 0.92420
    (0.5, 0.5, np.log(4.0) / 1.5),
    # ln[-1/(0.2*3 - 1)]/3 = ln(2.5)/3 = 0.30543
    (0.2, 2.0, np.log(2.5) / 3.0),
    # ln[-1/(0.3*2 - 1)]/2 = ln(2.5)/2 = 0.45815
    (0.3, 1.0, np.log(2.5) / 2.0),
])
def test_parallel(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, 'parallel') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln[1 + 0.5*ln(0.5)]/0.5 = -2*ln(0.653426) = 0.85105
    (0.5, 0.5, -2.0 * np.log(1.0 + 0.5 * np.log(0.5))),
    # -ln[1 + 2*ln(0.7)]/2 = -ln(0.286650)/2 = 0.62475
    (0.3, 2.0, -0.5 * np.log(1.0 + 2.0 * np.log(0.7))),
])
def test_crossflow_mixed_1(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, 'crossflow, mixed 1')
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln[1 + ln(1 - 0.25)/0.5] = -ln(0.424636) = 0.85652
    (0.5, 0.5, -np.log(1.0 + np.log(0.75) / 0.5)),
    # -ln[1 + ln(1 - 0.6)/2] = -ln(0.541855) = 0.61276
    (0.3, 2.0, -np.log(1.0 + np.log(0.4) / 2.0)),
])
def test_crossflow_mixed_2(P1, R1, expected):
    result = NTU_from_P_basic(P1, R1, 'crossflow, mixed 2')
    assert result == pytest.approx(expected, rel=1e-10)


def test_mixed_1_and_2_stream_swap_symmetry():
    # Swapping stream labels: P2 = P1*R1, R2 = 1/R1, NTU2 = NTU1*R1
    P1, R1 = 0.4, 0.8
    NTU1 = NTU_from_P_basic(P1, R1, 'crossflow, mixed 1')
    NTU2 = NTU_from_P_basic(P1 * R1, 1.0 / R1, 'crossflow, mixed 2')
    assert NTU2 == pytest.approx(NTU1 * R1, rel=1e-10)


@pytest.mark.parametrize("NTU1, R1", [(0.5, 0.5), (1.0, 1.0), (3.0, 0.75), (1.0, 2.0)])
def test_crossflow_unmixed(NTU1, R1):
    # expected NTU1 is the value used to generate P1 from the exact series
    P1 = crossflow_unmixed_P1(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, 'crossflow')
    assert result == pytest.approx(NTU1, rel=1e-6)


def test_default_subtype_is_unmixed_crossflow():
    # P1 from the exact series at NTU1 = 2, R1 = 0.5, so NTU1 must be 2
    P1 = crossflow_unmixed_P1(2.0, 0.5)
    assert NTU_from_P_basic(P1, 0.5) == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(0.5, 0.5), (1.0, 1.0), (3.0, 0.75), (1.0, 2.0)])
def test_crossflow_approximate(NTU1, R1):
    # expected NTU1 is the value used to generate P1 from the approximation
    P1 = crossflow_approximate_P1(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, 'crossflow approximate')
    assert result == pytest.approx(NTU1, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(0.5, 0.5), (1.0, 1.0), (1.5, 0.75), (0.8, 2.0)])
def test_crossflow_both_mixed(NTU1, R1):
    # NTU1 lies on the rising branch, below the maximum of P1(NTU1)
    P1 = crossflow_both_mixed_P1(NTU1, R1)
    result = NTU_from_P_basic(P1, R1, 'crossflow, mixed 1&2')
    assert result == pytest.approx(NTU1, rel=1e-6)


@pytest.mark.parametrize("P1, R1, subtype", [
    (0.99, 0.1, 'parallel'),            # 1 - 0.99*1.1 = -0.089 < 0
    (0.8, 2.0, 'counterflow'),          # 1 - 0.8*2 = -0.6 < 0
    (0.9, 1.0, 'crossflow, mixed 1'),   # 1 + ln(0.1) = -1.303 < 0
    (0.9, 1.0, 'crossflow, mixed 2'),   # 1 + ln(0.1) = -1.303 < 0
])
def test_unattainable_effectiveness_raises(P1, R1, subtype):
    with pytest.raises(Exception):
        NTU_from_P_basic(P1, R1, subtype)


def test_unknown_subtype_raises():
    with pytest.raises(Exception):
        NTU_from_P_basic(0.5, 0.5, 'not an exchanger')


# LOOKS WRONG: `subtype : float` is stated in Parameters, but it should be `str`, because the signature and the listed options are strings.
# LOOKS WRONG: the counterflow equation is given for all R1, but it should also state NTU1 = P1/(1 - P1) at R1 = 1, because the written form divides by zero there.
