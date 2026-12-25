import numpy as np
import pytest

from src.quantlib.impact import sqrt_impact


def test_buy_raises_price():
    # impact = 0.5 * 0.02 * sqrt(10000 / 1000000) = 0.5 * 0.02 * 0.1 = 0.001
    # fill = 100 * (1 + 0.001) = 100.1
    result = sqrt_impact(100.0, 1, 10_000.0, 1_000_000.0, 0.02, eta=0.5)
    assert result == pytest.approx(100.1, rel=1e-12)


def test_sell_lowers_price():
    # impact = 0.001; fill = 100 * (1 - 0.001) = 99.9
    result = sqrt_impact(100.0, -1, 10_000.0, 1_000_000.0, 0.02, eta=0.5)
    assert result == pytest.approx(99.9, rel=1e-12)


def test_order_equal_to_adv():
    # impact = 1.0 * 0.03 * sqrt(1) = 0.03; fill = 50 * 1.03 = 51.5
    result = sqrt_impact(50.0, 1, 5000.0, 5000.0, 0.03, eta=1.0)
    assert result == pytest.approx(51.5, rel=1e-12)


def test_order_larger_than_adv():
    # impact = 0.5 * 0.02 * sqrt(4) = 0.02; fill = 200 * 0.98 = 196
    result = sqrt_impact(200.0, -1, 4000.0, 1000.0, 0.02, eta=0.5)
    assert result == pytest.approx(196.0, rel=1e-12)


def test_quadrupling_volume_doubles_impact():
    # small: 1 * 0.02 * sqrt(0.01) = 0.002 -> 100.2
    # large: 1 * 0.02 * sqrt(0.04) = 0.004 -> 100.4
    small = sqrt_impact(100.0, 1, 100.0, 10_000.0, 0.02, eta=1.0)
    large = sqrt_impact(100.0, 1, 400.0, 10_000.0, 0.02, eta=1.0)
    assert small == pytest.approx(100.2, rel=1e-12)
    assert large == pytest.approx(100.4, rel=1e-12)


def test_zero_volume_gives_reference_price():
    # impact = eta * vol * sqrt(0) = 0; fill = 100
    assert sqrt_impact(100.0, 1, 0.0, 1000.0, 0.02, eta=0.5) == pytest.approx(100.0)


def test_zero_volatility_gives_reference_price():
    # impact = 0.5 * 0 * sqrt(0.1) = 0; fill = 100
    assert sqrt_impact(100.0, -1, 100.0, 1000.0, 0.0, eta=0.5) == pytest.approx(100.0)


def test_zero_eta_gives_reference_price():
    # impact = 0 * 0.02 * sqrt(0.1) = 0; fill = 100
    assert sqrt_impact(100.0, 1, 100.0, 1000.0, 0.02, eta=0.0) == pytest.approx(100.0)


def test_numpy_scalars_accepted():
    # impact = 0.5 * 0.02 * sqrt(0.01) = 0.001; fill = 100.1
    result = sqrt_impact(
        np.float64(100.0),
        1,
        np.float64(10.0),
        np.float64(1000.0),
        np.float64(0.02),
        eta=np.float64(0.5),
    )
    assert result == pytest.approx(100.1, rel=1e-12)


@pytest.mark.parametrize(
    "name", ["price", "direction", "volume_traded", "adv", "volatility", "eta"]
)
def test_array_argument_raises_type_error(name):
    kwargs = dict(
        price=100.0,
        direction=1,
        volume_traded=10.0,
        adv=1000.0,
        volatility=0.02,
        eta=0.5,
    )
    kwargs[name] = np.array([kwargs[name], kwargs[name]])
    with pytest.raises(TypeError):
        sqrt_impact(**kwargs)


@pytest.mark.parametrize(
    "name, value",
    [
        ("price", 0.0),
        ("price", -1.0),
        ("direction", 0),
        ("direction", 2),
        ("volume_traded", -1.0),
        ("adv", 0.0),
        ("adv", -1.0),
        ("volatility", -0.01),
        ("eta", -0.1),
    ],
)
def test_invalid_value_raises_value_error(name, value):
    kwargs = dict(
        price=100.0,
        direction=1,
        volume_traded=10.0,
        adv=1000.0,
        volatility=0.02,
        eta=0.5,
    )
    kwargs[name] = value
    with pytest.raises(ValueError):
        sqrt_impact(**kwargs)


# LOOKS WRONG: square-root impact is called the term familiar from the Almgren-Chriss literature, but I would expect it to be attributed to the empirical square-root law, because the Almgren-Chriss (2000) model uses linear impact.
# LOOKS WRONG: eta is called the "impact elasticity", but I would expect "impact coefficient", because eta is a multiplicative prefactor and the elasticity of impact with respect to order size is the exponent 0.5.
