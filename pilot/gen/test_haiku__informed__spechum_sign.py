# generated: haiku / informed / spechum-sign
import numpy as np
import pytest

import psychrolib
from psychrolib import GetSpecificHumFromHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)

# Documented relation (ASHRAE Handbook - Fundamentals 2017, ch. 1, eqn 9b):
#   q = W / (1 + W)
# where W is humidity ratio (kg_H2O / kg_dry_air) and q is specific humidity
# (kg_H2O / kg_moist_air). Both are dimensionless in SI.
# Expected values below are computed from that equation by hand.


def test_specific_humidity_w_0_01():
    # q = 0.01 / (1 + 0.01) = 0.01 / 1.01 = 0.00990099009900990...
    W = 0.01
    expected = 0.01 / 1.01
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_specific_humidity_w_0_02():
    # q = 0.02 / 1.02 = 0.01960784313725490...
    W = 0.02
    expected = 0.02 / 1.02
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_specific_humidity_w_0_1():
    # q = 0.1 / 1.1 = 0.09090909090909090...
    W = 0.1
    expected = 0.1 / 1.1
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_specific_humidity_w_0_5():
    # q = 0.5 / 1.5 = 1/3 = 0.33333333333333331...
    W = 0.5
    expected = 1.0 / 3.0
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_specific_humidity_w_1_0():
    # q = 1.0 / (1 + 1.0) = 1.0 / 2.0 = 0.5
    W = 1.0
    expected = 0.5
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_specific_humidity_w_100():
    # q = 100 / 101 = 0.99009900990099009...
    W = 100.0
    expected = 100.0 / 101.0
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)


def test_zero_humidity_ratio_gives_near_zero():
    # W = 0 is bounded to MIN_HUM_RATIO (about 1e-12), so q = MIN / (1 + MIN) ~ 1e-12.
    # Check that the result is effectively zero.
    result = GetSpecificHumFromHumRatio(0.0)
    assert result == pytest.approx(0.0, abs=1e-9)


def test_negative_humidity_ratio_raises():
    # Documented behaviour: negative humidity ratio is rejected.
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(-0.001)


def test_result_is_always_less_than_one_for_nonnegative_inputs():
    # q = W / (1 + W) < 1 for all W >= 0, since W < 1 + W.
    values = np.array([0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 10.0, 1000.0])
    for W in values:
        assert GetSpecificHumFromHumRatio(float(W)) < 1.0


def test_result_is_monotonically_increasing():
    # dq/dW = 1 / (1 + W)^2 > 0, so q increases with W.
    values = np.linspace(0.0, 2.0, 50)
    results = np.array([GetSpecificHumFromHumRatio(float(W)) for W in values])
    assert np.all(np.diff(results) > 0)


def test_inverse_relation_recovers_humidity_ratio():
    # Inverting q = W / (1 + W) gives W = q / (1 - q).
    # Round trip: for W = 0.25, q = 0.25 / 1.25 = 0.2, and 0.2 / (1 - 0.2) = 0.25.
    W = 0.25
    q = GetSpecificHumFromHumRatio(W)
    recovered_W = q / (1.0 - q)
    np.testing.assert_allclose(recovered_W, W, rtol=1e-12)
