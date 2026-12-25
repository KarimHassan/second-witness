import numpy as np
import pytest

from src.quantlib.impact import DEFAULT_SQRT_IMPACT_ETA, sqrt_impact

BASE = dict(price=100.0, direction=1, volume_traded=10_000.0,
            adv=1_000_000.0, volatility=0.02, eta=0.5)


def call(**overrides):
    return sqrt_impact(**{**BASE, **overrides})


def test_buy_fill_price():
    # impact = 0.5*0.02*sqrt(0.01) = 0.001; 100*(1+0.001) = 100.1
    assert call() == pytest.approx(100.1, rel=1e-12)


def test_sell_fill_price():
    # 100*(1-0.001) = 99.9
    assert call(direction=-1) == pytest.approx(99.9, rel=1e-12)


def test_order_equal_to_adv():
    # impact = 1.0*0.03*sqrt(1) = 0.03; 50*1.03 = 51.5
    result = call(price=50.0, volume_traded=500.0, adv=500.0, volatility=0.03, eta=1.0)
    assert result == pytest.approx(51.5, rel=1e-12)


def test_order_larger_than_adv():
    # impact = 0.5*0.02*sqrt(4) = 0.02; 100*0.98 = 98
    result = call(direction=-1, volume_traded=4_000_000.0)
    assert result == pytest.approx(98.0, rel=1e-12)


def test_quadrupling_volume_doubles_impact():
    # volume 10_000 -> impact 0.001 -> move 0.1; volume 40_000 -> 0.002 -> move 0.2
    assert call(volume_traded=40_000.0) - 100.0 == pytest.approx(0.2, rel=1e-9)


def test_marginal_impact_falls_with_size():
    first = call(volume_traded=10_000.0)
    second = call(volume_traded=20_000.0)
    third = call(volume_traded=30_000.0)
    assert third - second < second - first


def test_only_volume_to_adv_ratio_matters():
    # both ratios are 0.01, so both fills are 100.1
    assert call(volume_traded=1.0, adv=100.0) == pytest.approx(100.1, rel=1e-12)


def test_impact_scales_with_price():
    # 2000*(1+0.001) = 2002
    assert call(price=2000.0) == pytest.approx(2002.0, rel=1e-12)


@pytest.mark.parametrize("overrides", [
    {"volume_traded": 0.0},
    {"volatility": 0.0},
    {"eta": 0.0},
])
@pytest.mark.parametrize("direction", [1, -1])
def test_no_impact_returns_reference_price(overrides, direction):
    # impact = 0, so the fill is 100*(1+0) = 100
    assert call(direction=direction, **overrides) == pytest.approx(100.0, rel=1e-12)


def test_default_eta_is_module_constant():
    args = {k: v for k, v in BASE.items() if k != "eta"}
    assert sqrt_impact(**args) == pytest.approx(
        sqrt_impact(**args, eta=DEFAULT_SQRT_IMPACT_ETA), rel=1e-12)


def test_numpy_real_scalars_accepted():
    # same inputs as the buy case: 100.1
    result = call(price=np.float64(100.0), direction=np.int64(1),
                  volume_traded=np.int64(10_000), adv=np.float64(1_000_000.0))
    assert result == pytest.approx(100.1, rel=1e-12)


@pytest.mark.parametrize("name", list(BASE))
@pytest.mark.parametrize("bad", [np.array([1.0, 1.0]), [1.0], "1", None, 1 + 1j])
def test_non_real_scalar_raises_type_error(name, bad):
    with pytest.raises(TypeError):
        call(**{name: bad})


@pytest.mark.parametrize("name,bad", [
    ("price", 0.0),
    ("price", -1.0),
    ("direction", 0),
    ("direction", 2),
    ("direction", -2),
    ("volume_traded", -1.0),
    ("adv", 0.0),
    ("adv", -1.0),
    ("volatility", -0.01),
    ("eta", -0.1),
])
def test_out_of_range_raises_value_error(name, bad):
    with pytest.raises(ValueError):
        call(**{name: bad})


# LOOKS WRONG: square-root impact is called "the impact term familiar from the Almgren-Chriss literature", I would expect attribution to the square-root law literature (e.g. Barra/Torre, Toth et al. 2011), because the Almgren-Chriss (2000) optimal execution model uses linear impact.
