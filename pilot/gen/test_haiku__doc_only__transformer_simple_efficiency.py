# generated: haiku / doc-only / transformer.simple_efficiency
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


# Documented equation (per unit of rating, P_nom = transformer_rating):
#   P_in/P_nom = y + L_nol + L_fl * y^2, where y = P_out/P_nom
# Quadratic solution, positive root:
#   y = (-1 + sqrt(1 - 4*L_fl*(L_nol - P_in/P_nom))) / (2*L_fl)


def test_zero_input_no_load_loss_gives_expected_negative_output():
    # L_nol=0.1, L_fl=0.5, P_in=0, P_nom=1000
    # c = 0.1 - 0 = 0.1
    # disc = 1 - 4*0.5*0.1 = 1 - 0.2 = 0.8
    # y = (-1 + sqrt(0.8)) / (2*0.5) = -1 + 0.894427191 = -0.105572809
    # P_out = 1000 * -0.105572809 = -105.572809
    result = simple_efficiency(0.0, 0.1, 0.5, 1000.0)
    assert result == pytest.approx(-105.572809, rel=1e-6)


def test_zero_input_output_is_negative():
    # Same inputs as above: P_out = -105.57 < 0, matching the documented
    # behaviour that the transformer draws power from the grid at zero input.
    result = simple_efficiency(0.0, 0.1, 0.5, 1000.0)
    assert result < 0


def test_exact_solution_no_load_loss_one_per_unit_output():
    # L_nol=0.1, L_fl=0.5, P_out/P_nom = 1 should require
    # P_in/P_nom = 1 + 0.1 + 0.5*1^2 = 1.6, so P_in = 1600.
    # Check: c = 0.1 - 1.6 = -1.5
    # disc = 1 - 4*0.5*(-1.5) = 1 + 3 = 4, sqrt = 2
    # y = (-1 + 2) / (2*0.5) = 1, P_out = 1000 * 1 = 1000
    result = simple_efficiency(1600.0, 0.1, 0.5, 1000.0)
    assert result == pytest.approx(1000.0, rel=1e-9)


def test_exact_solution_no_load_loss_two_per_unit_output():
    # Target P_out/P_nom = 2: P_in/P_nom = 2 + 0.1 + 0.5*4 = 4.1, P_in = 4100.
    # c = 0.1 - 4.1 = -4.0
    # disc = 1 - 4*0.5*(-4.0) = 1 + 8 = 9, sqrt = 3
    # y = (-1 + 3) / 1 = 2, P_out = 1000 * 2 = 2000
    result = simple_efficiency(4100.0, 0.1, 0.5, 1000.0)
    assert result == pytest.approx(2000.0, rel=1e-9)


def test_zero_no_load_loss_exact_solution():
    # L_nol=0, L_fl=0.5, P_in=4000, P_nom=1000 -> P_in/P_nom = 4
    # Balance: 4 = y + 0 + 0.5*y^2, so y = 2 (0.5*4 = 2 and 2 + 2 = 4)
    # c = 0 - 4 = -4, disc = 1 - 4*0.5*(-4) = 1 + 8 = 9, sqrt = 3
    # y = (-1 + 3) / 1 = 2, P_out = 2000
    result = simple_efficiency(4000.0, 0.0, 0.5, 1000.0)
    assert result == pytest.approx(2000.0, rel=1e-9)


def test_positive_root_is_selected():
    # For P_in = 1600 (L_nol=0.1, L_fl=0.5, P_nom=1000), the roots are
    # y = (-1 + 2)/1 = 1 and y = (-1 - 2)/1 = -3.
    # The documented choice is the positive root: P_out = 1000, not -3000.
    result = simple_efficiency(1600.0, 0.1, 0.5, 1000.0)
    assert result > 0
    assert result == pytest.approx(1000.0, rel=1e-9)


def test_energy_conservation_holds_for_output():
    # Check the defining relation P_in = P_out + P_nom*L_nol + P_nom*L_fl*(P_out/P_nom)^2
    # using the returned P_out, for several operating points.
    no_load, full_load, rating = 0.1, 0.5, 1000.0
    for p_in in [0.0, 500.0, 1600.0, 4100.0]:
        p_out = simple_efficiency(p_in, no_load, full_load, rating)
        losses = rating * no_load + rating * full_load * (p_out / rating) ** 2
        assert p_in == pytest.approx(p_out + losses, rel=1e-9, abs=1e-6)


def test_output_increases_monotonically_with_input():
    # Output power should increase strictly with input power.
    inputs = np.array([-100.0, 0.0, 500.0, 1600.0, 4100.0])
    outputs = np.array(
        [simple_efficiency(p, 0.1, 0.5, 1000.0) for p in inputs]
    )
    assert np.all(np.diff(outputs) > 0)


def test_negative_input_gives_more_negative_output_than_zero_input():
    # L_nol=0.1, L_fl=0.5, P_nom=1000.
    # P_in = -100 -> y + 0.1 + 0.5*y^2 = -0.1 -> 0.5y^2 + y + 0.2 = 0
    # disc = 1 - 0.4 = 0.6, y = -1 + sqrt(0.6) = -0.225403331
    # P_out = -225.403331, which is more negative than P_out(0) = -105.572809
    result = simple_efficiency(-100.0, 0.1, 0.5, 1000.0)
    zero_result = simple_efficiency(0.0, 0.1, 0.5, 1000.0)
    assert result == pytest.approx(-225.403331, rel=1e-6)
    assert result < zero_result


def test_output_scales_linearly_with_rating():
    # Fractions are per unit of rating, so doubling P_in and P_nom doubles P_out.
    # P_in=1600, P_nom=1000 -> P_out=1000; P_in=3200, P_nom=2000 -> P_out=2000.
    small = simple_efficiency(1600.0, 0.1, 0.5, 1000.0)
    large = simple_efficiency(3200.0, 0.1, 0.5, 2000.0)
    assert large == pytest.approx(2.0 * small, rel=1e-9)


def test_array_input_matches_scalar_results():
    # Vectorised call should match element-wise scalar results.
    # Expected: [-105.572809, 1000.0, 2000.0] for P_in = [0, 1600, 4100].
    p_in = np.array([0.0, 1600.0, 4100.0])
    result = simple_efficiency(p_in, 0.1, 0.5, 1000.0)
    expected = np.array([-105.572809, 1000.0, 2000.0])
    assert np.asarray(result) == pytest.approx(expected, rel=1e-6)
