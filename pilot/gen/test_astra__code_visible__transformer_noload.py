# generated: astra / code-visible / transformer-noload
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


@pytest.mark.parametrize("input_power", [-10000, -5000, 0, 5000, 10000])
def test_lossless_transformer(input_power):
    output = simple_efficiency(input_power, 0, 0, 10000)
    assert output == pytest.approx(input_power)


@pytest.mark.parametrize(
    "input_power, no_load_loss, rating, expected",
    [
        (0, 0.01, 10000, -100),
        (100, 0.01, 10000, 0),
        (5000, 0.01, 10000, 4900),
        (-5000, 0.01, 10000, -5100),
        (25000, 0.002, 50000, 24900),
    ],
)
def test_constant_loss_only(input_power, no_load_loss, rating, expected):
    output = simple_efficiency(input_power, no_load_loss, 0, rating)
    assert output == pytest.approx(expected, rel=1e-12, abs=1e-10)


@pytest.mark.parametrize(
    "input_power, no_load_loss, load_loss, rating, expected",
    [
        (10200, 0, 0.02, 10000, 10000),
        (5050, 0, 0.02, 10000, 5000),
        (-4950, 0, 0.02, 10000, -5000),
        (10300, 0.01, 0.02, 10000, 10000),
        (5150, 0.01, 0.02, 10000, 5000),
        (100, 0.01, 0.02, 10000, 0),
        (-4850, 0.01, 0.02, 10000, -5000),
        (-9700, 0.01, 0.02, 10000, -10000),
        (12288, 0, 0.02, 10000, 12000),
    ],
)
def test_known_operating_points(
    input_power, no_load_loss, load_loss, rating, expected
):
    output = simple_efficiency(input_power, no_load_loss, load_loss, rating)
    assert output == pytest.approx(expected, rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("rating", [1000, 25000, 1500000])
@pytest.mark.parametrize(
    "no_load_loss, load_loss",
    [
        (0, 0),
        (0.005, 0),
        (0, 0.025),
        (0.005, 0.025),
        (0.01, 0.08),
    ],
)
def test_recovers_output_from_power_balance(rating, no_load_loss, load_loss):
    # Construct inputs from independently specified output operating points.
    expected = rating * np.array([-1.0, -0.6, -0.1, 0, 0.1, 0.5, 1.0, 1.2])
    constant_loss = rating * no_load_loss
    variable_loss = load_loss * expected**2 / rating
    input_power = expected + constant_loss + variable_loss

    output = simple_efficiency(input_power, no_load_loss, load_loss, rating)

    np.testing.assert_allclose(output, expected, rtol=1e-12, atol=1e-9)


def test_zero_input_supplies_both_losses_from_grid():
    rating = 10000
    no_load_loss = 0.01
    load_loss = 0.02

    output = simple_efficiency(0, no_load_loss, load_loss, rating)

    assert output < -rating * no_load_loss
    assert -output == pytest.approx(
        rating * no_load_loss + load_loss * output**2 / rating,
        rel=1e-12,
    )


def test_zero_input_without_constant_loss():
    assert simple_efficiency(0, 0, 0.025, 10000) == pytest.approx(0)


def test_reverse_flow_uses_root_continuous_with_lossless_solution():
    # Both -10000 W and -30000 W satisfy the balance at this input.
    # The physical branch is the one closer to the lossless output.
    output = simple_efficiency(-7500, 0, 0.25, 10000)
    assert output == pytest.approx(-10000)


def test_repeated_quadratic_root():
    output = simple_efficiency(-10000, 0, 0.25, 10000)
    assert output == pytest.approx(-20000)


def test_tiny_load_loss_preserves_precision():
    input_power = np.array([-9000.0, -1.0, 0.0, 1.0, 9000.0])
    output = simple_efficiency(input_power, 0, 1e-16, 10000)
    np.testing.assert_allclose(output, input_power, rtol=1e-14, atol=0)


def test_broadcasting_transformer_parameters():
    rating = np.array([[10000.0], [50000.0]])
    no_load_loss = np.array([[0.01], [0.004]])
    load_loss = np.array([0.0, 0.01, 0.03])
    expected = rating * np.array([-0.5, 0.0, 0.75])
    input_power = expected + rating * no_load_loss + load_loss * expected**2 / rating

    output = simple_efficiency(input_power, no_load_loss, load_loss, rating)

    assert output.shape == expected.shape
    np.testing.assert_allclose(output, expected, rtol=1e-12, atol=1e-10)
