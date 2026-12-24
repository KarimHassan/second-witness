# generated: haiku / undocumented / transformer-noload
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency

# Loss arguments are per-unit of transformer_rating: the implementation uses
# them directly in the quadratic, without dividing by the rating. The equation
# the implementation solves, in normalized terms, is:
#   input_norm = output_norm + load_loss * output_norm**2 + no_load_loss / 2


def test_zero_losses_zero_input_gives_zero_output():
    assert simple_efficiency(0.0, 0.0, 0.0, 1000.0) == pytest.approx(0.0, abs=1e-12)


def test_no_losses_output_equals_input():
    assert simple_efficiency(1000.0, 0.0, 0.0, 1000.0) == pytest.approx(1000.0)


def test_no_load_loss_only_output_is_input_minus_half_no_load_loss():
    # With load_loss = 0: output_norm = input_norm - no_load_loss / 2
    # input 1010 W at rating 1000 W, no_load_loss 0.02 pu -> output 1000 W
    assert simple_efficiency(1010.0, 0.02, 0.0, 1000.0) == pytest.approx(1000.0)


def test_no_load_loss_enters_as_half_on_input_side():
    # input_norm 0.5, no_load_loss 0.2 -> output_norm 0.5 - 0.1 = 0.4
    assert simple_efficiency(500.0, 0.2, 0.0, 1000.0) == pytest.approx(400.0)


def test_load_loss_only_quadratic_case():
    # rating 1000, load_loss 0.01, no_load 0:
    # output_norm = 1.0 solves 1.0 + 0.01 * 1.0**2 = 1.01
    assert simple_efficiency(1010.0, 0.0, 0.01, 1000.0) == pytest.approx(1000.0)


def test_both_losses_quadratic_case():
    # rating 1000, no_load 0.02 pu, load_loss 0.005 pu:
    # output_norm = 2.0 solves 2.0 + 0.005 * 2.0**2 + 0.01 = 2.03
    assert simple_efficiency(2030.0, 0.02, 0.005, 1000.0) == pytest.approx(2000.0)


def test_output_satisfies_defining_equation():
    rating = 1.0
    for no_load in [0.0, 0.01, 0.05]:
        for load in [0.0, 0.005, 0.02]:
            for p in np.linspace(0.05, 1.5, 30):
                x = simple_efficiency(p, no_load, load, rating)
                residual = x + load * x * x + no_load / 2 - p
                assert residual == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("k", [0.5, 2.0, 10.0])
def test_output_scales_linearly_with_rating(k):
    base = simple_efficiency(1.01, 0.02, 0.01, 1.0)
    rating = 1000.0 * k
    scaled = simple_efficiency(1.01 * rating, 0.02, 0.01, rating)
    assert scaled == pytest.approx(base * rating, rel=1e-9)


def test_array_inputs_match_scalar_calls():
    inputs = np.array([0.1, 0.5, 1.0, 1.2])
    out = simple_efficiency(inputs * 1000.0, 0.01, 0.004, 1000.0)
    expected = np.array(
        [simple_efficiency(p * 1000.0, 0.01, 0.004, 1000.0) for p in inputs]
    )
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_output_increases_with_input():
    p = np.linspace(0.05, 2.0, 200)
    out = simple_efficiency(p, 0.01, 0.005, 1.0)
    assert np.all(np.diff(out) > 0)


def test_output_never_exceeds_input_with_nonnegative_losses():
    p = np.linspace(0.05, 2.0, 100)
    out = simple_efficiency(p, 0.02, 0.01, 1.0)
    assert np.all(out <= p)
    assert np.all(out >= 0)
