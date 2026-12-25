import math

import numpy as np
import pytest

from src.quantlib.credit import hazard_rate_to_survival_probability


def test_typical_value():
    # exp(-0.02 * 5) = exp(-0.1) = 0.9048374180359595
    assert hazard_rate_to_survival_probability(0.02, 5.0) == pytest.approx(0.9048374180359595, rel=1e-12)


def test_unit_rate_unit_tenor():
    # exp(-1 * 1) = 1/e = 0.36787944117144233
    assert hazard_rate_to_survival_probability(1.0, 1.0) == pytest.approx(0.36787944117144233, rel=1e-12)


def test_fractional_tenor():
    # exp(-0.10 * 0.25) = exp(-0.025) = 0.9753099120283326
    assert hazard_rate_to_survival_probability(0.10, 0.25) == pytest.approx(0.9753099120283326, rel=1e-12)


def test_half_life():
    # exp(-ln(2)/4 * 4) = exp(-ln 2) = 0.5
    assert hazard_rate_to_survival_probability(math.log(2) / 4, 4.0) == pytest.approx(0.5, rel=1e-12)


def test_zero_hazard_rate():
    # exp(-0 * 10) = 1
    assert hazard_rate_to_survival_probability(0.0, 10.0) == pytest.approx(1.0)


def test_zero_tenor():
    # exp(-0.3 * 0) = 1
    assert hazard_rate_to_survival_probability(0.3, 0.0) == pytest.approx(1.0)


def test_both_zero():
    # exp(0) = 1
    assert hazard_rate_to_survival_probability(0.0, 0.0) == pytest.approx(1.0)


def test_large_exponent_stays_in_range():
    # exp(-5 * 100) = exp(-500), about 7.12e-218
    result = hazard_rate_to_survival_probability(5.0, 100.0)
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(math.exp(-500.0), rel=1e-10, abs=0.0)


def test_small_exponent():
    # exp(-1e-8 * 1) is approximately 1 - 1e-8 + 5e-17
    result = hazard_rate_to_survival_probability(1e-8, 1.0)
    assert result == pytest.approx(1.0 - 1e-8 + 5e-17, rel=1e-14)


@pytest.mark.parametrize("lam", [0.001, 0.05, 0.5, 2.0])
@pytest.mark.parametrize("t", [0.1, 1.0, 7.0, 30.0])
def test_matches_formula_and_range(lam, t):
    result = hazard_rate_to_survival_probability(lam, t)
    # expected = exp(-lam * t)
    assert result == pytest.approx(float(np.exp(-lam * t)), rel=1e-12, abs=0.0)
    assert 0.0 <= result <= 1.0


def test_multiplicative_over_tenor():
    # Q(2 + 3) = Q(2) * Q(3) for a constant hazard rate
    q5 = hazard_rate_to_survival_probability(0.04, 5.0)
    q2 = hazard_rate_to_survival_probability(0.04, 2.0)
    q3 = hazard_rate_to_survival_probability(0.04, 3.0)
    assert q5 == pytest.approx(q2 * q3, rel=1e-12)


def test_decreasing_in_tenor():
    values = [hazard_rate_to_survival_probability(0.03, t) for t in (0.0, 1.0, 5.0, 10.0)]
    assert all(a > b for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("lam, t", [(-0.01, 1.0), (0.01, -1.0), (-0.01, -1.0)])
def test_negative_inputs_raise(lam, t):
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(lam, t)
