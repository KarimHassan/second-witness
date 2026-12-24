# generated: haiku / undocumented / spechum-sign
import numpy as np
import pytest
import psychrolib
from psychrolib import GetSpecificHumFromHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference relation (SI, dimensionless kg/kg): specific humidity q = W / (1 + W),
# where W is the humidity ratio. The current implementation uses (1 - W) in the
# denominator, so the value-based tests below are expected to fail against it.


@pytest.mark.parametrize(
    "hum_ratio, expected",
    [
        (0.001, 1 / 1001),   # 0.001 / 1.001
        (0.005, 1 / 201),    # 0.005 / 1.005
        (0.01, 1 / 101),     # 0.01 / 1.01
        (0.02, 1 / 51),      # 0.02 / 1.02
        (0.03, 3 / 103),     # 0.03 / 1.03
        (0.1, 1 / 11),       # 0.1 / 1.1
        (0.5, 1 / 3),        # 0.5 / 1.5
    ],
)
def test_known_values_match_w_over_one_plus_w(hum_ratio, expected):
    result = GetSpecificHumFromHumRatio(hum_ratio)
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_zero_humidity_ratio_gives_zero():
    result = GetSpecificHumFromHumRatio(0.0)
    assert result == pytest.approx(0.0, abs=1e-9)


def test_tiny_positive_humidity_ratio_is_bounded_near_zero():
    result = GetSpecificHumFromHumRatio(1e-15)
    assert result >= 0.0
    assert result < 1e-6


def test_specific_humidity_is_less_than_humidity_ratio_for_positive_input():
    for hum_ratio in (0.001, 0.01, 0.05, 0.2):
        result = GetSpecificHumFromHumRatio(hum_ratio)
        assert result < hum_ratio


def test_result_is_strictly_increasing_in_hum_ratio():
    hum_ratios = np.linspace(0.0, 0.05, 101)
    results = np.array([GetSpecificHumFromHumRatio(w) for w in hum_ratios])
    assert np.all(np.diff(results) > 0.0)


def test_matches_formula_across_typical_range():
    hum_ratios = np.linspace(0.001, 0.05, 50)
    expected = hum_ratios / (1.0 + hum_ratios)
    results = np.array([GetSpecificHumFromHumRatio(w) for w in hum_ratios])
    np.testing.assert_allclose(results, expected, rtol=1e-12, atol=0.0)


def test_round_trip_with_specific_humidity_inverse():
    # If q = W / (1 + W), then W = q / (1 - q). Check the forward map inverts exactly.
    for hum_ratio in (0.002, 0.01, 0.025, 0.08):
        q = GetSpecificHumFromHumRatio(hum_ratio)
        recovered_w = q / (1.0 - q)
        assert recovered_w == pytest.approx(hum_ratio, rel=1e-12, abs=0.0)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(-0.001)


def test_returns_float():
    result = GetSpecificHumFromHumRatio(0.01)
    assert isinstance(result, float)
