# generated: haiku / doc-only / psychrolib.GetSpecificHumFromHumRatio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetSpecificHumFromHumRatio


def test_zero_humidity_ratio_gives_zero_specific_humidity():
    # q = W / (1 + W); W = 0 -> q = 0 / (1 + 0) = 0
    assert GetSpecificHumFromHumRatio(0.0) == pytest.approx(0.0, abs=1e-15)


def test_unit_humidity_ratio_gives_one_half():
    # q = 1 / (1 + 1) = 0.5
    assert GetSpecificHumFromHumRatio(1.0) == pytest.approx(0.5, rel=1e-12)


def test_typical_humidity_ratio_0p01():
    # q = 0.01 / 1.01 = 0.00990099009900990...
    expected = 0.01 / 1.01
    assert GetSpecificHumFromHumRatio(0.01) == pytest.approx(expected, rel=1e-12)


def test_typical_humidity_ratio_0p02():
    # q = 0.02 / 1.02 = 0.01960784313725490...
    expected = 0.02 / 1.02
    assert GetSpecificHumFromHumRatio(0.02) == pytest.approx(expected, rel=1e-12)


def test_humidity_ratio_0p1():
    # q = 0.1 / 1.1 = 0.0909090909090909...
    expected = 0.1 / 1.1
    assert GetSpecificHumFromHumRatio(0.1) == pytest.approx(expected, rel=1e-12)


def test_humidity_ratio_half():
    # q = 0.5 / 1.5 = 0.3333333333333333...
    expected = 0.5 / 1.5
    assert GetSpecificHumFromHumRatio(0.5) == pytest.approx(expected, rel=1e-12)


def test_small_humidity_ratio_approximately_equals_ratio():
    # For small W, q = W / (1 + W) ~ W. Using W = 1e-9:
    # q = 1e-9 / (1 + 1e-9) = 9.99999999e-10 (relative difference from W is ~1e-9)
    W = 1e-9
    expected = W / (1.0 + W)
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(expected, rel=1e-12)
    assert GetSpecificHumFromHumRatio(W) == pytest.approx(W, rel=1e-6)


def test_exact_identity_for_sample_values():
    # Check q * (1 + W) == W for each sample: q = W/(1+W) => q + qW = W.
    for W in [0.001, 0.005, 0.01, 0.02, 0.1, 0.25, 0.5, 1.0, 2.0]:
        q = GetSpecificHumFromHumRatio(W)
        assert q * (1.0 + W) == pytest.approx(W, rel=1e-12)


def test_round_trip_inverse_relation():
    # Inverse of q = W/(1+W) is W = q/(1-q). Check W -> q -> W round trip.
    for W in [0.0005, 0.003, 0.01, 0.05, 0.2, 0.75, 3.0]:
        q = GetSpecificHumFromHumRatio(W)
        W_back = q / (1.0 - q)
        assert W_back == pytest.approx(W, rel=1e-12)


def test_output_strictly_between_zero_and_one_for_positive_inputs():
    for W in [1e-6, 1e-3, 0.01, 0.1, 1.0, 10.0, 1e3, 1e6]:
        q = GetSpecificHumFromHumRatio(W)
        assert 0.0 < q < 1.0


def test_output_strictly_increasing_in_humidity_ratio():
    # dq/dW = 1/(1+W)^2 > 0, so q must increase with W.
    Ws = np.linspace(0.0, 2.0, 41)
    qs = np.array([GetSpecificHumFromHumRatio(float(W)) for W in Ws])
    assert np.all(np.diff(qs) > 0.0)


def test_large_humidity_ratio_approaches_one():
    # W = 1e6: q = 1e6 / (1 + 1e6) = 0.999999000001000...
    # Difference from 1 is 1/(1 + 1e6) ~ 1e-6.
    q = GetSpecificHumFromHumRatio(1e6)
    expected = 1e6 / (1.0 + 1e6)
    assert q == pytest.approx(expected, rel=1e-12)
    assert 1.0 - q == pytest.approx(1.0 / (1.0 + 1e6), rel=1e-6)


def test_numpy_float_input_matches_python_float():
    # Input given as numpy float64 should produce the same result as a Python float.
    W = 0.012
    q_py = GetSpecificHumFromHumRatio(W)
    q_np = GetSpecificHumFromHumRatio(np.float64(W))
    assert float(q_np) == pytest.approx(q_py, rel=1e-15)
    assert float(q_np) == pytest.approx(W / (1.0 + W), rel=1e-12)
