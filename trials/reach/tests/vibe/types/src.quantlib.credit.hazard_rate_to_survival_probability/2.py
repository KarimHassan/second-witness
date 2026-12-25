import math

import numpy as np
import pytest

from src.quantlib.credit import hazard_rate_to_survival_probability


def test_typical_value():
    # exp(-0.02 * 5) = exp(-0.1) = 0.9048374180359595
    result = hazard_rate_to_survival_probability(0.02, 5.0)
    assert result == pytest.approx(0.9048374180359595, rel=1e-12)


def test_unit_hazard_unit_tenor():
    # exp(-1 * 1) = 0.36787944117144233
    result = hazard_rate_to_survival_probability(1.0, 1.0)
    assert result == pytest.approx(0.36787944117144233, rel=1e-12)


def test_fractional_tenor():
    # exp(-0.10 * 0.5) = exp(-0.05) = 0.951229424500714
    result = hazard_rate_to_survival_probability(0.10, 0.5)
    assert result == pytest.approx(0.951229424500714, rel=1e-12)


def test_half_life():
    # exp(-ln(2)/4 * 4) = exp(-ln 2) = 0.5
    result = hazard_rate_to_survival_probability(math.log(2) / 4.0, 4.0)
    assert result == pytest.approx(0.5, rel=1e-12)


def test_large_exponent():
    # exp(-2 * 30) = exp(-60) = 8.75651076269652e-27
    result = hazard_rate_to_survival_probability(2.0, 30.0)
    assert result == pytest.approx(8.75651076269652e-27, rel=1e-10, abs=0.0)


def test_small_exponent():
    # exp(-1e-8 * 1) = 1 - 1e-8 + 5e-17 = 0.99999999000000005
    result = hazard_rate_to_survival_probability(1e-8, 1.0)
    assert result == pytest.approx(0.99999999000000005, rel=1e-14)


def test_zero_hazard_rate():
    # exp(-0 * 10) = 1
    assert hazard_rate_to_survival_probability(0.0, 10.0) == pytest.approx(1.0)


def test_zero_tenor():
    # exp(-0.3 * 0) = 1
    assert hazard_rate_to_survival_probability(0.3, 0.0) == pytest.approx(1.0)


def test_both_zero():
    # exp(-0 * 0) = 1
    assert hazard_rate_to_survival_probability(0.0, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("hazard_rate", [0.0, 0.001, 0.05, 0.5, 5.0, 100.0])
@pytest.mark.parametrize("tenor_years", [0.0, 0.25, 1.0, 10.0, 50.0])
def test_result_in_unit_interval(hazard_rate, tenor_years):
    result = hazard_rate_to_survival_probability(hazard_rate, tenor_years)
    assert 0.0 <= result <= 1.0


def test_survival_multiplies_over_tenors():
    # exp(-0.07 * 5) = exp(-0.07 * 2) * exp(-0.07 * 3)
    whole = hazard_rate_to_survival_probability(0.07, 5.0)
    parts = hazard_rate_to_survival_probability(
        0.07, 2.0
    ) * hazard_rate_to_survival_probability(0.07, 3.0)
    assert whole == pytest.approx(parts, rel=1e-12)


def test_decreasing_in_tenor():
    values = [hazard_rate_to_survival_probability(0.03, t) for t in (0.0, 1.0, 5.0, 10.0)]
    assert np.all(np.diff(values) < 0)


def test_decreasing_in_hazard_rate():
    values = [hazard_rate_to_survival_probability(h, 5.0) for h in (0.0, 0.01, 0.1, 1.0)]
    assert np.all(np.diff(values) < 0)


def test_negative_hazard_rate_raises():
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(-0.01, 1.0)


def test_negative_tenor_raises():
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(0.01, -1.0)
