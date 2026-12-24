# generated: haiku / informed / transformer-noload
# Expected values below follow the documented equation in the Notes section:
#   P_in/P_nom = P_out/P_nom + L_no + L_full * (P_out/P_nom)^2
# The implementation sets c = no_load_loss/2 - P_in/P_nom, where the documented
# equation has c = L_no - P_in/P_nom. The factor of 1/2 on the no-load term is not
# explained in the docstring. Tests that involve a nonzero no_load_loss are therefore
# expected to fail against the current code. Tests with no_load_loss == 0 should pass.
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


def _conservation_residual(p_in, p_out, no_load, full_load, rating):
    # Documented power balance in watts:
    # P_in = P_out + L_no*P_nom + L_full*P_nom*(P_out/P_nom)^2
    return p_in - p_out - no_load * rating - full_load * p_out ** 2 / rating


def test_documented_equation_positive_case():
    # Choose x = P_out/P_nom = 0.5, L_full = 0.04, L_no = 0.02, P_nom = 1000 W.
    # Load loss fraction = 0.04 * 0.5^2 = 0.01.
    # P_in/P_nom = 0.5 + 0.02 + 0.01 = 0.53, so P_in = 530 W.
    # Expected P_out = 0.5 * 1000 = 500 W.
    # Current code: c = 0.01 - 0.53 = -0.52, disc = sqrt(1 + 0.0832) ~ 1.04077,
    # output ~ 2*(-0.52)/(-2.04077) ~ 509.6 W, which does not match.
    result = simple_efficiency(530.0, 0.02, 0.04, 1000.0)
    assert result == pytest.approx(500.0, abs=1e-9)


def test_documented_equation_zero_load_loss_limit():
    # With L_full = 0, the documented equation is linear: x = P_in/P_nom - L_no.
    # P_in = 1000 W, P_nom = 1000 W, L_no = 0.02 -> x = 1.0 - 0.02 = 0.98.
    # Expected P_out = 980 W.
    # Current code: c = 0.01 - 1.0 = -0.99, disc = 1, output = 2*(-0.99)/(-2) = 0.99 -> 990 W.
    result = simple_efficiency(1000.0, 0.02, 0.0, 1000.0)
    assert result == pytest.approx(980.0, abs=1e-9)


def test_quadratic_term_with_zero_no_load_loss():
    # L_no = 0, L_full = 0.04, x = 0.5.
    # P_in/P_nom = 0.5 + 0.04 * 0.25 = 0.51 -> P_in = 510 W.
    # Expected P_out = 500 W.
    # Check: c = -0.51, disc = sqrt(1 + 0.16*0.51) = sqrt(1.0816) = 1.04,
    # output = 2*(-0.51)/(-2.04) = 0.5 -> 500 W.
    result = simple_efficiency(510.0, 0.0, 0.04, 1000.0)
    assert result == pytest.approx(500.0, abs=1e-9)


def test_array_inputs_zero_no_load_loss():
    # Elementwise check with L_no = 0, L_full = 0.04, P_nom = 1000 W.
    # x = 0.5 -> P_in = 510 W -> P_out = 500 W.
    # x = 0.3 -> P_in = 0.3 + 0.04*0.09 = 0.3036 -> 303.6 W -> P_out = 300 W.
    p_in = np.array([510.0, 303.6])
    result = simple_efficiency(p_in, 0.0, 0.04, 1000.0)
    np.testing.assert_allclose(result, np.array([500.0, 300.0]), rtol=1e-9)


def test_scaling_with_transformer_rating_zero_no_load_loss():
    # Doubling P_in and P_nom should double P_out.
    # Base case: P_in = 510 W, P_nom = 1000 W -> 500 W.
    # Scaled case: P_in = 1020 W, P_nom = 2000 W -> 2 * 500 = 1000 W.
    result = simple_efficiency(1020.0, 0.0, 0.04, 2000.0)
    assert result == pytest.approx(1000.0, abs=1e-9)


@pytest.mark.parametrize(
    "input_power, no_load, load, rating",
    [
        (530.0, 0.02, 0.04, 1000.0),   # positive input, nonzero no-load loss
        (1000.0, 0.01, 0.02, 1000.0),  # full-rating input
        (250.0, 0.03, 0.10, 500.0),    # light input, large load loss
        (0.0, 0.02, 0.04, 1000.0),     # zero input, output should be negative
        (-100.0, 0.02, 0.04, 1000.0),  # negative input (grid draw), bidirectional
    ],
)
def test_output_satisfies_documented_power_balance(input_power, no_load, load, rating):
    # Each returned P_out must satisfy the documented conservation equation:
    # P_in - P_out - L_no*P_nom - L_full*P_out^2/P_nom = 0.
    p_out = simple_efficiency(input_power, no_load, load, rating)
    residual = _conservation_residual(input_power, p_out, no_load, load, rating)
    assert residual == pytest.approx(0.0, abs=1e-6)


def test_zero_input_gives_negative_output():
    # Docstring: zero input power gives negative output (transformer draws from grid).
    # Documented root for P_in = 0, L_no = 0.02, L_full = 0.04: the positive-root
    # formula gives a negative value, since c_doc = 0.02 > 0 makes both roots negative.
    p_out = simple_efficiency(0.0, 0.02, 0.04, 1000.0)
    assert p_out < 0.0
    residual = _conservation_residual(0.0, p_out, 0.02, 0.04, 1000.0)
    assert residual == pytest.approx(0.0, abs=1e-6)
