# generated: haiku / code-visible / spechum-sign
import numpy as np
import pytest

import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetSpecificHumFromHumRatio


# Expected relation (ASHRAE Fundamentals ch. 1, eqn 9b):
#     specific humidity q = W / (1 + W)
# where W is the humidity ratio in kg_H2O / kg_Dry_Air.


def test_zero_humidity_ratio_gives_zero():
    assert GetSpecificHumFromHumRatio(0.0) == pytest.approx(0.0, abs=1e-6)


def test_known_value_w_0_01():
    # 0.01 / 1.01
    assert GetSpecificHumFromHumRatio(0.01) == pytest.approx(0.00990099009900990, rel=1e-9)


def test_known_value_w_0_02():
    # 0.02 / 1.02
    assert GetSpecificHumFromHumRatio(0.02) == pytest.approx(0.0196078431372549, rel=1e-9)


def test_known_value_w_0_1():
    # 0.1 / 1.1 = 1/11
    assert GetSpecificHumFromHumRatio(0.1) == pytest.approx(1.0 / 11.0, rel=1e-9)


def test_known_value_w_0_5():
    # 0.5 / 1.5 = 1/3
    assert GetSpecificHumFromHumRatio(0.5) == pytest.approx(1.0 / 3.0, rel=1e-9)


def test_tiny_positive_ratio_is_approximately_identity():
    w = 1e-6
    assert GetSpecificHumFromHumRatio(w) == pytest.approx(w / (1.0 + w), rel=1e-6)


def test_matches_formula_over_grid():
    w = np.linspace(0.0, 0.05, 501)
    expected = w / (1.0 + w)
    actual = np.array([GetSpecificHumFromHumRatio(float(x)) for x in w])
    assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12)


def test_output_is_less_than_input_for_positive_ratio():
    w = np.linspace(0.001, 0.05, 50)
    q = np.array([GetSpecificHumFromHumRatio(float(x)) for x in w])
    assert np.all(q < w)


def test_output_is_strictly_increasing():
    w = np.linspace(0.0, 0.05, 200)
    q = np.array([GetSpecificHumFromHumRatio(float(x)) for x in w])
    assert np.all(np.diff(q) > 0)


def test_output_bounded_between_zero_and_one():
    w = np.linspace(0.0, 10.0, 100)
    q = np.array([GetSpecificHumFromHumRatio(float(x)) for x in w])
    assert np.all(np.isfinite(q))
    assert np.all(q >= 0.0)
    assert np.all(q < 1.0)


def test_round_trip_with_inverse_relation():
    # Inverse of q = W/(1+W) is W = q/(1-q)
    for w in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]:
        q = GetSpecificHumFromHumRatio(w)
        w_back = q / (1.0 - q)
        assert w_back == pytest.approx(w, rel=1e-9)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(-0.001)


def test_returns_python_float():
    result = GetSpecificHumFromHumRatio(0.01)
    assert isinstance(result, float)
