# generated: astra / undocumented / transformer-noload
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


@pytest.mark.parametrize(
    "input_power, no_load_loss, load_loss, rating, expected",
    [
        (0.0, 0.0, 0.0, 1000.0, 0.0),
        (500.0, 0.0, 0.0, 1000.0, 500.0),
        (1500.0, 0.0, 0.0, 1000.0, 1500.0),
        (500.0, 0.02, 0.0, 1000.0, 490.0),
        (0.0, 0.02, 0.0, 1000.0, -10.0),
        (10.0, 0.02, 0.04, 1000.0, 0.0),
        (510.0, 0.0, 0.04, 1000.0, 500.0),
        (520.0, 0.02, 0.04, 1000.0, 500.0),
        (1050.0, 0.02, 0.04, 1000.0, 1000.0),
        (1600.0, 0.02, 0.04, 1000.0, 1500.0),
        (-89.6, 0.02, 0.04, 1000.0, -100.0),
        (0.0, 0.019992, 0.04, 1000.0, -10.0),
        (520000.0, 0.02, 0.04, 1000000.0, 500000.0),
    ],
)
def test_simple_efficiency_known_values(
    input_power, no_load_loss, load_loss, rating, expected
):
    actual = simple_efficiency(input_power, no_load_loss, load_loss, rating)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("rating", [1.0, 2500.0, 1e6])
@pytest.mark.parametrize("no_load_loss", [0.0, 0.003, 0.02])
@pytest.mark.parametrize("load_loss", [0.0, 1e-14, 0.015, 0.08])
def test_simple_efficiency_power_balance(rating, no_load_loss, load_loss):
    expected = rating * np.array(
        [-0.5, -0.01, 0.0, 0.001, 0.1, 0.5, 0.9, 1.0, 1.25, 2.0]
    )

    # Construct input power independently from the specified output and losses.
    fixed_loss = rating * no_load_loss / 2
    winding_loss = load_loss * expected**2 / rating
    input_power = expected + fixed_loss + winding_loss

    actual = simple_efficiency(input_power, no_load_loss, load_loss, rating)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15 * rating)


def test_simple_efficiency_array_parameters():
    input_power = np.array([500.0, 500.0, 510.0, 520.0, 2100.0])
    no_load_loss = np.array([0.0, 0.02, 0.0, 0.02, 0.02])
    load_loss = np.array([0.0, 0.0, 0.04, 0.04, 0.04])
    rating = np.array([1000.0, 1000.0, 1000.0, 1000.0, 2000.0])
    expected = np.array([500.0, 490.0, 500.0, 500.0, 2000.0])

    with np.errstate(divide="raise", invalid="raise"):
        actual = simple_efficiency(input_power, no_load_loss, load_loss, rating)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_simple_efficiency_broadcasting():
    input_power = np.array([[10.0], [520.0], [1050.0]])
    load_loss = np.array([0.0, 0.04])
    expected = np.array([
        [0.0, 0.0],
        [510.0, 500.0],
        [1040.0, 1000.0],
    ])

    actual = simple_efficiency(input_power, 0.02, load_loss, 1000.0)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_simple_efficiency_very_small_load_loss():
    input_power = np.array([10.0, 10.001, 100.0, 500.0, 1000.0])
    expected = input_power - 10.0

    actual = simple_efficiency(input_power, 0.02, 1e-18, 1000.0)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_simple_efficiency_near_zero_output():
    rating = 1000.0
    no_load_loss = 0.02
    load_loss = 0.04
    expected = np.array([-1e-6, -1e-8, 0.0, 1e-8, 1e-6])
    input_power = 10.0 + expected + load_loss * expected**2 / rating

    actual = simple_efficiency(input_power, no_load_loss, load_loss, rating)

    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=3e-15)


def test_simple_efficiency_zero_discriminant():
    # At the quadratic's minimum, the two real roots coincide.
    actual = simple_efficiency(-1000.0, 0.0, 0.25, 1000.0)

    assert actual == pytest.approx(-2000.0, rel=1e-12)
