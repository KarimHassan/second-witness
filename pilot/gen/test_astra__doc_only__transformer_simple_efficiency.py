# generated: astra / doc-only / transformer.simple_efficiency
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


@pytest.mark.parametrize(
    "input_power, no_load_loss, load_loss, transformer_rating, expected",
    [
        # P_in = P_out + P_nom * (L_no_load + L_load * (P_out / P_nom)**2)
        (1030, 0.01, 0.02, 1000, 1000),  # 1000 + 10 + 20 * 1**2 = 1030
        (515, 0.01, 0.02, 1000, 500),  # 500 + 10 + 20 * 0.5**2 = 515
        (261.25, 0.01, 0.02, 1000, 250),  # 250 + 10 + 20 * 0.25**2 = 261.25
        (10, 0.01, 0.02, 1000, 0),  # 0 + 10 + 20 * 0**2 = 10
        (-485, 0.01, 0.02, 1000, -500),  # -500 + 10 + 20 * (-0.5)**2 = -485
        (-970, 0.01, 0.02, 1000, -1000),  # -1000 + 10 + 20 * (-1)**2 = -970
        (1555, 0.01, 0.02, 1000, 1500),  # 1500 + 10 + 20 * 1.5**2 = 1555
        (505, 0, 0.02, 1000, 500),  # 500 + 0 + 20 * 0.5**2 = 505
        (0, 0, 0.02, 1000, 0),  # 0 + 0 + 20 * 0**2 = 0
        (0, 0.19, 0.25, 1000, -200),  # -200 + 190 + 250 * (-0.2)**2 = 0
        (625, 0, 0.5, 1000, 500),  # 500 + 0 + 500 * 0.5**2 = 625
        (2000, 0, 1, 1000, 1000),  # 1000 + 0 + 1000 * 1**2 = 2000
        (1000, 1, 0.1, 1000, 0),  # 0 + 1000 + 100 * 0**2 = 1000
        (507500, 0.0025, 0.02, 1000000, 500000),  # 500000 + 2500 + 20000 * 0.5**2 = 507500
    ],
)
def test_simple_efficiency_known_outputs(
    input_power, no_load_loss, load_loss, transformer_rating, expected
):
    actual = simple_efficiency(
        input_power, no_load_loss, load_loss, transformer_rating
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_zero_input_consumes_power():
    # D = 1 - 4 * 0.01 * (0.002 - 0 / 10000) = 0.99992
    # Rationalizing the positive root gives 2 * (0 - 10000 * 0.002) / (1 + sqrt(D)).
    expected = -40 / (1 + np.sqrt(0.99992))
    actual = simple_efficiency(0, 0.002, 0.01, 10000)
    assert actual == pytest.approx(expected, rel=1e-11)
    assert actual < 0


def test_simple_efficiency_selects_positive_square_root():
    # x = P_out / 1000 satisfies 0.25*x**2 + x + 0.75 = 0.
    # x = (-1 + sqrt(1 - 4 * 0.25 * 0.75)) / 0.5 = -1.
    expected = -1000  # 1000 * (-1) = -1000, whereas the other root gives -3000.
    actual = simple_efficiency(-625, 0.125, 0.25, 1000)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_simple_efficiency_zero_discriminant():
    # D = 1 - 4 * 0.5 * (0.125 - (-375 / 1000)) = 0.
    expected = -1000  # 1000 * (-1 + sqrt(0)) / (2 * 0.5) = -1000
    actual = simple_efficiency(-375, 0.125, 0.5, 1000)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "input_power, no_load_loss, transformer_rating, expected",
    [
        (750, 0, 1000, 750),  # 750 - 1000 * 0 = 750
        (750, 0.01, 1000, 740),  # 750 - 1000 * 0.01 = 740
        (0, 0.01, 1000, -10),  # 0 - 1000 * 0.01 = -10
        (-750, 0.01, 1000, -760),  # -750 - 1000 * 0.01 = -760
        (0, 0, 1000, 0),  # 0 - 1000 * 0 = 0
    ],
)
def test_simple_efficiency_zero_load_loss(
    input_power, no_load_loss, transformer_rating, expected
):
    # With L_load = 0, conservation of energy reduces to a linear equation.
    actual = simple_efficiency(input_power, no_load_loss, 0, transformer_rating)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_array_input():
    input_power = np.array([-970, -485, 10, 261.25, 515, 1030], dtype=float)
    expected = np.array([
        -1000,  # -1000 + 10 + 20 * (-1)**2 = -970
        -500,  # -500 + 10 + 20 * (-0.5)**2 = -485
        0,  # 0 + 10 + 20 * 0**2 = 10
        250,  # 250 + 10 + 20 * 0.25**2 = 261.25
        500,  # 500 + 10 + 20 * 0.5**2 = 515
        1000,  # 1000 + 10 + 20 * 1**2 = 1030
    ])
    actual = simple_efficiency(input_power, 0.01, 0.02, 1000)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
