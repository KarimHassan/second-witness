# generated: haiku / code-visible / transformer-noload
"""Tests for pvlib.transformer.simple_efficiency.

Expected values come from the closed-form solution of the loss model in the
function's Notes:

    P_in / S = x + L_no + L_full * x**2,   where x = P_out / S

The documented constant term is the full no-load loss L_no. The current
implementation uses no_load_loss / 2 instead. Tests that depend on the
constant term are expected to fail until the implementation matches the
documented model.
"""
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


def _reference_output(p_in, no_load_loss, load_loss, rating):
    """Positive root of L_full*x**2 + x + (L_no - P_in/S) = 0, scaled by S."""
    p = p_in / rating
    c = no_load_loss - p
    if load_loss == 0:
        x = -c
    else:
        x = (-1.0 + np.sqrt(1.0 - 4.0 * load_loss * c)) / (2.0 * load_loss)
    return x * rating


def test_lossless_returns_input_power():
    assert simple_efficiency(1000.0, 0.0, 0.0, 1000.0) == pytest.approx(
        1000.0, rel=1e-12)


def test_no_load_loss_only_subtracts_constant_loss():
    # With no load-dependent loss, P_out = P_in - S * L_no.
    # S = 1000 W, L_no = 0.01, P_in = 500 W  ->  P_out = 490 W.
    result = simple_efficiency(500.0, 0.01, 0.0, 1000.0)
    assert result == pytest.approx(490.0, rel=1e-12)


def test_load_loss_only_hand_computed():
    # x = 0.5 gives P_in/S = 0.5 + 0.02 * 0.25 = 0.505, so P_in = 1010 W.
    # The discriminant is sqrt(1.0404) = 1.02 exactly, so P_out = 1000 W.
    result = simple_efficiency(1010.0, 0.0, 0.02, 2000.0)
    assert result == pytest.approx(1000.0, rel=1e-12)


def test_no_load_and_load_loss_hand_computed():
    # x = 0.5 gives P_in/S = 0.5 + 0.01 + 0.02 * 0.25 = 0.515, so P_in = 1030 W.
    result = simple_efficiency(1030.0, 0.01, 0.02, 2000.0)
    assert result == pytest.approx(1000.0, rel=1e-9)


@pytest.mark.parametrize(
    "p_in, no_load_loss, load_loss, rating",
    [
        (500.0, 0.01, 0.0, 1000.0),
        (3.0e5, 0.003, 0.015, 5.0e5),
        (-2.0e4, 0.004, 0.02, 1.0e6),
        (1.0e5, 0.0, 0.03, 1.0e6),
        (9.5e5, 0.002, 0.008, 1.0e6),
    ],
)
def test_matches_closed_form_reference(p_in, no_load_loss, load_loss, rating):
    expected = _reference_output(p_in, no_load_loss, load_loss, rating)
    result = simple_efficiency(p_in, no_load_loss, load_loss, rating)
    assert result == pytest.approx(expected, rel=1e-9, abs=1e-6)


def test_round_trip_through_forward_loss_model():
    # Build input power from chosen output power using the forward model,
    # then check that the function recovers the output power.
    rating = 1.0e5
    no_load_loss = 0.004
    load_loss = 0.012
    x = np.linspace(0.0, 1.2, 13)
    p_out = x * rating
    p_in = rating * (x + no_load_loss + load_loss * x**2)
    result = simple_efficiency(p_in, no_load_loss, load_loss, rating)
    np.testing.assert_allclose(result, p_out, rtol=1e-9, atol=1e-6)


def test_zero_input_power_gives_negative_output():
    # The docstring states the transformer draws power from the grid at zero
    # input when it stays connected, so the output is negative.
    result = simple_efficiency(0.0, 0.005, 0.01, 1000.0)
    assert result < 0.0


def test_negative_input_power_gives_more_negative_output():
    p_in = np.linspace(-2.0e5, 2.0e5, 401)
    result = simple_efficiency(p_in, 0.003, 0.012, 1.0e6)
    assert np.all(np.diff(result) > 0.0)


def test_output_below_input_for_positive_power_with_losses():
    p_in = np.linspace(1.0e4, 1.0e6, 50)
    result = simple_efficiency(p_in, 0.002, 0.01, 1.0e6)
    assert np.all(result > 0.0)
    assert np.all(result < p_in)


def test_array_input_matches_scalar_evaluation():
    p_in = np.array([-5.0e4, 0.0, 2.5e5, 8.0e5])
    vectorized = simple_efficiency(p_in, 0.003, 0.012, 1.0e6)
    scalar = np.array([
        simple_efficiency(float(p), 0.003, 0.012, 1.0e6) for p in p_in
    ])
    np.testing.assert_allclose(vectorized, scalar, rtol=1e-12, atol=1e-9)


def test_output_scales_linearly_with_transformer_rating():
    k = 3.7
    p_in = 4.0e5
    rating = 1.0e6
    base = simple_efficiency(p_in, 0.003, 0.012, rating)
    scaled = simple_efficiency(k * p_in, 0.003, 0.012, k * rating)
    assert scaled == pytest.approx(k * base, rel=1e-12)
