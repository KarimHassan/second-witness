import math

import numpy as np
import pytest

from ht.hx import NTU_from_P_basic


def check(P1, R1, subtype, expected, rel=1e-9):
    result = NTU_from_P_basic(P1=P1, R1=R1, subtype=subtype)
    assert result == pytest.approx(expected, rel=rel)


def crossflow_unmixed_P1(NTU1, R1):
    # Exact series for single-pass crossflow, both fluids unmixed:
    # P1 = 1/(R1*NTU1) * sum_n [1 - exp(-NTU1)*sum_{m<=n} NTU1^m/m!]
    #                        * [1 - exp(-R1*NTU1)*sum_{m<=n} (R1*NTU1)^m/m!]
    a, b = NTU1, R1 * NTU1
    term_a, term_b = math.exp(-a), math.exp(-b)
    cdf_a, cdf_b = term_a, term_b
    total = 0.0
    for n in range(80):
        total += (1.0 - cdf_a) * (1.0 - cdf_b)
        term_a *= a / (n + 1)
        term_b *= b / (n + 1)
        cdf_a += term_a
        cdf_b += term_b
    return total / b


def mixed_both_P1(NTU1, R1):
    # 1/P1 = 1/(1-exp(-NTU1)) + R1/(1-exp(-R1*NTU1)) - 1/NTU1
    return 1.0 / (1.0 / -np.expm1(-NTU1) + R1 / -np.expm1(-R1 * NTU1) - 1.0 / NTU1)


def test_counterflow_documented_example():
    # ln((1-0.0975)/(1-0.975))/0.9 = ln(36.1)/0.9 = 3.98476985
    check(0.975, 0.1, 'counterflow', 3.984769850376482)


def test_counterflow_R_below_one():
    # ln((1-0.25)/(1-0.5))/(1-0.5) = ln(1.5)/0.5 = 0.8109302162
    check(0.5, 0.5, 'counterflow', math.log(1.5) / 0.5)


def test_counterflow_R_above_one():
    # ln((1-0.8)/(1-0.4))/(1-2) = -ln(1/3) = 1.0986122887
    check(0.4, 2.0, 'counterflow', math.log(3.0))


def test_counterflow_balanced_streams():
    # limit as R1 -> 1: P1/(1-P1) = 0.6/0.4 = 1.5
    check(0.6, 1.0, 'counterflow', 1.5)


def test_parallel_R_below_one():
    # -ln(1-0.4*1.5)/1.5 = -ln(0.4)/1.5 = 0.6108604879
    check(0.4, 0.5, 'parallel', -math.log(0.4) / 1.5)


def test_parallel_R_above_one():
    # -ln(1-0.25*3)/3 = -ln(0.25)/3 = 0.4620981204
    check(0.25, 2.0, 'parallel', -math.log(0.25) / 3.0)


def test_mixed_1_R_below_one():
    # -ln(1+0.5*ln(0.5))/0.5 = -ln(0.6534264097)/0.5, about 0.85105
    check(0.5, 0.5, 'crossflow, mixed 1', -math.log(1.0 + 0.5 * math.log(0.5)) / 0.5)


def test_mixed_1_R_above_one():
    # -ln(1+2*ln(0.75))/2 = -ln(0.4246358551)/2, about 0.42826
    check(0.25, 2.0, 'crossflow, mixed 1', -math.log(1.0 + 2.0 * math.log(0.75)) / 2.0)


def test_mixed_2_R_below_one():
    # -ln(1+ln(1-0.25)/0.5) = -ln(0.4246358551), about 0.85653
    check(0.5, 0.5, 'crossflow, mixed 2', -math.log(1.0 + math.log(0.75) / 0.5))


def test_mixed_2_R_above_one():
    # -ln(1+ln(1-0.6)/2) = -ln(0.5418546341), about 0.61275
    check(0.3, 2.0, 'crossflow, mixed 2', -math.log(1.0 + math.log(0.4) / 2.0))


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (0.5, 0.5), (0.8, 2.0)])
def test_mixed_both(NTU1, R1):
    # P1 from the forward relation on the rising branch; e.g. NTU1=1, R1=1:
    # 1/P1 = 2/(1-exp(-1)) - 1 = 2.1639534, so P1 = 0.4621172
    P1 = float(mixed_both_P1(NTU1, R1))
    check(P1, R1, 'crossflow, mixed 1&2', NTU1, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0), (3.0, 0.8)])
def test_crossflow_unmixed(NTU1, R1):
    # P1 from the exact infinite series; the inverse must recover NTU1
    P1 = crossflow_unmixed_P1(NTU1, R1)
    check(P1, R1, 'crossflow', NTU1, rel=1e-6)


def test_default_subtype_is_exact_crossflow():
    # P1 from the exact series at NTU1=1.5, R1=0.7
    P1 = crossflow_unmixed_P1(1.5, 0.7)
    assert NTU_from_P_basic(P1=P1, R1=0.7) == pytest.approx(1.5, rel=1e-6)


@pytest.mark.parametrize("NTU1, R1", [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0)])
def test_crossflow_approximate(NTU1, R1):
    # Standard approximation: P1 = 1-exp(NTU1^0.22/R1*(exp(-R1*NTU1^0.78)-1))
    # e.g. NTU1=1, R1=1: 1-exp(exp(-1)-1) = 0.4685364
    P1 = 1.0 - math.exp(NTU1**0.22 / R1 * math.expm1(-R1 * NTU1**0.78))
    check(P1, R1, 'crossflow approximate', NTU1, rel=1e-6)


def test_parallel_unattainable_documented_example():
    # 1 - 0.99*1.1 = -0.089 < 0, so no real NTU1 exists
    with pytest.raises(ValueError):
        NTU_from_P_basic(P1=0.99, R1=0.1, subtype='parallel')


@pytest.mark.parametrize("P1, R1, subtype", [
    (0.6, 2.0, 'counterflow'),         # (1-1.2)/(1-0.6) = -0.5 < 0
    (0.5, 2.0, 'crossflow, mixed 1'),  # 1+2*ln(0.5) = -0.386 < 0
    (0.6, 2.0, 'crossflow, mixed 2'),  # 1-0.6*2 = -0.2 < 0
])
def test_unattainable_effectiveness_raises(P1, R1, subtype):
    with pytest.raises(Exception):
        NTU_from_P_basic(P1=P1, R1=R1, subtype=subtype)


# LOOKS WRONG: the counterflow equation is given as the only analytical form, expected an added case NTU1 = P1/(1 - P1) for R1 = 1, because the stated expression is 0/0 there.
# LOOKS WRONG: `subtype : float` is stated, expected `str`, because every listed value is a string.
