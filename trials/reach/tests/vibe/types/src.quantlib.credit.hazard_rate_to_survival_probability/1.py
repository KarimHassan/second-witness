import math

import numpy as np
import pytest

from src.quantlib.credit import hazard_rate_to_survival_probability


@pytest.mark.parametrize(
    "hazard_rate, tenor_years, expected",
    [
        # exp(-0.02 * 5) = exp(-0.1)
        (0.02, 5.0, 0.9048374180359595),
        # exp(-0.1 * 1) = exp(-0.1)
        (0.1, 1.0, 0.9048374180359595),
        # exp(-0.5 * 2) = exp(-1)
        (0.5, 2.0, 0.36787944117144233),
        # exp(-1 * 1) = exp(-1)
        (1.0, 1.0, 0.36787944117144233),
        # exp(-0.05 * 10) = exp(-0.5)
        (0.05, 10.0, 0.6065306597126334),
        # exp(-0.04 * 0.25) = exp(-0.01)
        (0.04, 0.25, 0.9900498337491681),
        # exp(-2 * 3) = exp(-6)
        (2.0, 3.0, 0.0024787521766663585),
    ],
)
def test_known_values(hazard_rate, tenor_years, expected):
    result = hazard_rate_to_survival_probability(hazard_rate, tenor_years)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("tenor_years", [0.0, 0.5, 1.0, 30.0])
def test_zero_hazard_gives_certain_survival(tenor_years):
    # exp(-0 * T) = exp(0) = 1
    assert hazard_rate_to_survival_probability(0.0, tenor_years) == pytest.approx(1.0)


@pytest.mark.parametrize("hazard_rate", [0.0, 0.01, 1.0, 50.0])
def test_zero_tenor_gives_certain_survival(hazard_rate):
    # exp(-lambda * 0) = exp(0) = 1
    assert hazard_rate_to_survival_probability(hazard_rate, 0.0) == pytest.approx(1.0)


def test_small_exponent():
    # exp(-1e-8 * 1) = 1 - 1e-8 + 5e-17
    result = hazard_rate_to_survival_probability(1e-8, 1.0)
    assert result == pytest.approx(0.99999999000000005, rel=1e-14)


def test_large_exponent_stays_in_range():
    # exp(-100 * 100) = exp(-10000), which underflows to 0 in double precision
    result = hazard_rate_to_survival_probability(100.0, 100.0)
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(0.0, abs=1e-300)


def test_result_within_unit_interval():
    for hazard_rate in np.linspace(0.0, 3.0, 13):
        for tenor_years in np.linspace(0.0, 40.0, 17):
            result = hazard_rate_to_survival_probability(
                float(hazard_rate), float(tenor_years)
            )
            assert 0.0 <= result <= 1.0


def test_decreasing_in_tenor():
    results = [
        hazard_rate_to_survival_probability(0.03, t) for t in (0.0, 1.0, 5.0, 10.0)
    ]
    assert all(a > b for a, b in zip(results, results[1:]))


def test_decreasing_in_hazard_rate():
    results = [
        hazard_rate_to_survival_probability(h, 5.0) for h in (0.0, 0.01, 0.05, 0.5)
    ]
    assert all(a > b for a, b in zip(results, results[1:]))


def test_multiplicative_over_consecutive_periods():
    # exp(-0.07 * (2 + 3)) = exp(-0.07 * 2) * exp(-0.07 * 3)
    whole = hazard_rate_to_survival_probability(0.07, 5.0)
    parts = hazard_rate_to_survival_probability(
        0.07, 2.0
    ) * hazard_rate_to_survival_probability(0.07, 3.0)
    assert whole == pytest.approx(parts, rel=1e-12)


def test_depends_only_on_product():
    # 0.02 * 10 = 0.2 * 1 = 0.2
    assert hazard_rate_to_survival_probability(0.02, 10.0) == pytest.approx(
        math.exp(-0.2), rel=1e-12
    )
    assert hazard_rate_to_survival_probability(0.2, 1.0) == pytest.approx(
        math.exp(-0.2), rel=1e-12
    )


@pytest.mark.parametrize(
    "hazard_rate, tenor_years",
    [(-0.01, 1.0), (0.01, -1.0), (-0.01, -1.0), (-0.01, 0.0), (0.0, -1.0)],
)
def test_negative_inputs_raise(hazard_rate, tenor_years):
    with pytest.raises(ValueError):
        hazard_rate_to_survival_probability(hazard_rate, tenor_years)
