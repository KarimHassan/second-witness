import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def crossflow_unmixed_P(NTU, R):
    # Exact series for both fluids unmixed (Mason):
    # P1 = 1/(R*NTU) * sum_n [1 - e^-NTU sum_{m<=n} NTU^m/m!]
    #                      * [1 - e^-(R NTU) sum_{m<=n} (R NTU)^m/m!]
    a, b = NTU, R * NTU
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


@pytest.mark.parametrize("P1, R1, expected", [
    # ln((1 - 0.25)/(1 - 0.5))/(1 - 0.5) = 2 ln 1.5
    (0.5, 0.5, 2.0 * np.log(1.5)),
    # ln((1 - 0.6)/(1 - 0.3))/(1 - 2) = ln(7/4)
    (0.3, 2.0, np.log(1.75)),
    # ln((1 - 0.0975)/0.025)/0.9 = ln(36.1)/0.9
    (0.975, 0.1, np.log(36.1) / 0.9),
])
def test_counterflow(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='counterflow') == pytest.approx(expected, rel=1e-10)


def test_counterflow_equal_capacity_rates():
    # Limit R -> 1 of the counterflow equation: P/(1 - P) = 0.6/0.4 = 1.5
    assert NTU_from_P_basic(0.6, 1.0, subtype='counterflow') == pytest.approx(1.5, rel=1e-9)


@pytest.mark.parametrize("P1, R1, expected", [
    # ln(1/(1 - 0.4*1.5))/1.5 = ln(2.5)/1.5
    (0.4, 0.5, np.log(2.5) / 1.5),
    # ln(1/(1 - 0.2*3))/3 = ln(2.5)/3
    (0.2, 2.0, np.log(2.5) / 3.0),
    # ln(1/(1 - 0.45*2))/2 = ln(10)/2
    (0.45, 1.0, np.log(10.0) / 2.0),
])
def test_parallel(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='parallel') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 + 0.5 ln(1 - 0.5))/0.5 = -2 ln(1 - 0.5 ln 2)
    (0.5, 0.5, -2.0 * np.log(1.0 - 0.5 * np.log(2.0))),
    # -ln(1 + 2 ln(1 - 0.2))/2 = -ln(1 + 2 ln 0.8)/2
    (0.2, 2.0, -np.log(1.0 + 2.0 * np.log(0.8)) / 2.0),
])
def test_crossflow_mixed_1(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("P1, R1, expected", [
    # -ln(1 + ln(1 - 0.25)/0.5) = -ln(1 + 2 ln 0.75)
    (0.5, 0.5, -np.log(1.0 + 2.0 * np.log(0.75))),
    # -ln(1 + ln(1 - 0.6)/2) = -ln(1 + ln(0.4)/2)
    (0.3, 2.0, -np.log(1.0 + np.log(0.4) / 2.0)),
])
def test_crossflow_mixed_2(P1, R1, expected):
    assert NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 2') == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("NTU, R1", [(0.5, 0.5), (1.0, 1.0), (2.0, 0.7), (1.0, 2.0), (3.0, 0.3)])
def test_crossflow_unmixed_inverts_exact_series(NTU, R1):
    P1 = crossflow_unmixed_P(NTU, R1)
    assert NTU_from_P_basic(P1, R1, subtype='crossflow') == pytest.approx(NTU, rel=1e-6)


def test_default_subtype_is_crossflow():
    # P1 is from the unmixed series at NTU = 1.5, R = 0.8
    P1 = crossflow_unmixed_P(1.5, 0.8)
    assert NTU_from_P_basic(P1, 0.8) == pytest.approx(1.5, rel=1e-6)


@pytest.mark.parametrize("NTU, R1", [(0.5, 0.5), (1.0, 1.0), (2.0, 0.7), (1.0, 2.0)])
def test_crossflow_approximate(NTU, R1):
    # P1 = 1 - exp(NTU^0.22 (exp(-R NTU^0.78) - 1)/R)
    P1 = 1.0 - np.exp(NTU**0.22 * (np.exp(-R1 * NTU**0.78) - 1.0) / R1)
    assert NTU_from_P_basic(P1, R1, subtype='crossflow approximate') == pytest.approx(NTU, rel=1e-6)


@pytest.mark.parametrize("NTU, R1", [(0.3, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 2.0)])
def test_crossflow_both_mixed(NTU, R1):
    # 1/P1 = 1/(1 - e^-NTU) + R/(1 - e^-(R NTU)) - 1/NTU
    P1 = 1.0 / (1.0 / (1.0 - np.exp(-NTU)) + R1 / (1.0 - np.exp(-R1 * NTU)) - 1.0 / NTU)
    assert NTU_from_P_basic(P1, R1, subtype='crossflow, mixed 1&2') == pytest.approx(NTU, rel=1e-6)


def test_parallel_unreachable_effectiveness_raises():
    # Maximum P1 = 1/(1 + 0.1) = 0.909 < 0.99
    with pytest.raises(Exception):
        NTU_from_P_basic(0.99, 0.1, subtype='parallel')


# NOT SETTLED: with both fluids mixed, P1 is not monotonic in NTU1, so some P1 values have two solutions; should the function always return the smaller NTU1?

# WORDING: "subtype : float" should be "subtype : str".
# WORDING: the counterflow equation is shown without its R1 = 1 case; add the limit NTU1 = P1/(1 - P1).
