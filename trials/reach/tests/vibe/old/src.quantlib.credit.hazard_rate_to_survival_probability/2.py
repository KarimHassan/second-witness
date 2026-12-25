import math

import numpy as np
import pytest

from src.quantlib.credit import hazard_rate_to_survival_probability


def test_typical_values():
    # exp(-0.02 * 5) = exp(-0.1) = 0.9048374180359595
    result = hazard_rate_to_survival_probability(0.02, 5.0)
    assert result == pytest.approx(0.9048374180359595, rel=1e-12)


def test_unit_hazard_unit_tenor():
    # exp(-1 * 1) = exp(-1) = 0.36787944117144233
    result = hazard_rate_to_survival_probability(1.0, 1.0)
    assert result == pytest.approx(0.36787944117144233, rel=1e-12)


def test_fractional_tenor():
    # exp(-0.10 * 0.5) = exp(-0.05) = 0.951229424500714
    result = hazard_rate_to_survival_probability(0.10, 0.5)
    assert result == pytest.approx(0.951229424500714, rel=1e-12)


def test_high_hazard_long_tenor():
    # exp(-0.5 * 30) = exp(-15) = 3.059023205018258e-07
    result = hazard_rate_to_survival_probability(0.5, 30.0)
    assert result == pytest.approx(3.059023205018258e-07, rel=1e-10, abs=0.0)


def test_zero_hazard_rate():
    # exp(-0 * 10) = exp(0) = 1
    assert hazard_rate_to_survival_probability(0.0, 10.0) == pytest.approx(1.0)


def test_zero_tenor():
    # exp(-0.3 * 0) = exp(0) = 1
    assert hazard_rate_to_survival_probability(0.3, 0.0) == pytest.approx(1.0)


def test_both_zero():
    # exp(-0 * 0) = 1
    assert hazard_rate_to_survival_probability(0.0, 0.0) == pytest.approx(1.0)


def test_very_large_exponent_stays_in_range():
    # exp(-100 * 100) = exp(-10000), which underflows to 0.0 in double precision
    result = hazard_rate_to_survival_probability(100.0, 100.0)
    assert result == pytest.approx(0.0, abs=1e-300)


def test_small_product():
    # exp(-1e-8 * 1) = 1 - 1e-8 + 5e-17 = 0.99999999000000005
    result = hazard_rate_to_survival_probability(1e-8, 1.0)
    assert result == pytest.approx(0.99999999000000005, rel=1e-14)


def test_result_in_unit_interval_over_grid():
    for lam in np.linspace(0.0, 2.0, 9):
        for t in np.linspace(0.0, 40.0, 9):
            q = hazard_rate_to_survival_probability(float(lam), float(t))
            # Q = exp(-lam * t) lies in [0, 1] for lam, t >= 0
            assert 0.0 <= q <= 1.0
            assert q == pytest.approx(math.exp(-lam * t), rel=1e-12, abs=0.0)


def test_multiplicative_over_time():
    # Q(2 + 3) = exp(-0.04 * 5) = exp(-0.04 * 2) * exp(-0.04 * 3)
    q2 = hazard_rate_to_survival_probability(0.04, 2.0)
    q3 = hazard_rate_to_survival_probability(0.04, 3.0)
    q5 = hazard_rate_to_survival_probability(0.04, 5.0)
    assert q5 == pytest.approx(q2 * q3, rel=1e-12)


def test_negative_hazard_rate_raises():
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(-0.01, 1.0)


def test_negative_tenor_raises():
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(0.01, -1.0)


def test_both_negative_raises():
    # -lambda * T would be negative here, but both inputs are invalid
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(-0.01, -1.0)
