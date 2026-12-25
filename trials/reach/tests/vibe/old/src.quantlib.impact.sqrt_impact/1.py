import numpy as np
import pytest

from src.quantlib.impact import DEFAULT_SQRT_IMPACT_ETA, sqrt_impact


def call(**overrides):
    args = dict(
        price=100.0,
        direction=1,
        volume_traded=10_000.0,
        adv=1_000_000.0,
        volatility=0.02,
        eta=0.5,
    )
    args.update(overrides)
    return sqrt_impact(**args)


def test_buy_raises_price():
    # impact = 0.5 * 0.02 * sqrt(0.01) = 0.001; fill = 100 * (1 + 0.001) = 100.1
    assert call() == pytest.approx(100.1, rel=1e-12)


def test_sell_lowers_price():
    # impact = 0.001; fill = 100 * (1 - 0.001) = 99.9
    assert call(direction=-1) == pytest.approx(99.9, rel=1e-12)


def test_order_equal_to_adv():
    # impact = 1.0 * 0.03 * sqrt(1) = 0.03; fill = 50 * 1.03 = 51.5
    result = call(price=50.0, volume_traded=500.0, adv=500.0, volatility=0.03, eta=1.0)
    assert result == pytest.approx(51.5, rel=1e-12)


def test_order_larger_than_adv():
    # impact = 0.5 * 0.02 * sqrt(4) = 0.02; fill = 100 * 0.98 = 98
    result = call(direction=-1, volume_traded=4_000_000.0)
    assert result == pytest.approx(98.0, rel=1e-12)


def test_quadrupling_volume_doubles_impact():
    # impact at 1% of ADV = 0.001, so the move is 0.1
    # impact at 4% of ADV = 0.5 * 0.02 * 0.2 = 0.002, so the move is 0.2
    small = call(volume_traded=10_000.0) - 100.0
    large = call(volume_traded=40_000.0) - 100.0
    assert small == pytest.approx(0.1, rel=1e-9)
    assert large == pytest.approx(0.2, rel=1e-9)


def test_marginal_impact_falls_with_size():
    fills = [call(volume_traded=v) for v in (10_000.0, 20_000.0, 30_000.0)]
    assert fills[1] > fills[0]
    assert fills[2] - fills[1] < fills[1] - fills[0]


def test_only_participation_ratio_matters():
    # 100 / 10_000 = 0.01, the same ratio as the base case; fill = 100.1
    assert call(volume_traded=100.0, adv=10_000.0) == pytest.approx(100.1, rel=1e-12)


def test_impact_scales_with_price():
    # fill = 2500 * (1 + 0.001) = 2502.5
    assert call(price=2500.0) == pytest.approx(2502.5, rel=1e-12)


def test_impact_linear_in_volatility():
    # impact = 0.5 * 0.04 * 0.1 = 0.002; fill = 100.2
    assert call(volatility=0.04) == pytest.approx(100.2, rel=1e-12)


def test_impact_linear_in_eta():
    # impact = 1.5 * 0.02 * 0.1 = 0.003; fill = 100.3
    assert call(eta=1.5) == pytest.approx(100.3, rel=1e-12)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("name", ["volume_traded", "volatility", "eta"])
def test_zero_impact_inputs_leave_price_unchanged(name, direction):
    # one factor is 0, so impact = 0 and fill = 100
    result = call(direction=direction, **{name: 0.0})
    assert result == pytest.approx(100.0, rel=1e-12)


def test_default_eta_is_documented_constant():
    implicit = sqrt_impact(100.0, 1, 10_000.0, 1_000_000.0, 0.02)
    # fill = 100 * (1 + eta_default * 0.02 * sqrt(0.01))
    expected = 100.0 * (1.0 + DEFAULT_SQRT_IMPACT_ETA * 0.02 * 0.1)
    assert implicit == pytest.approx(expected, rel=1e-12)


def test_numpy_scalars_accepted():
    result = call(
        price=np.float64(100.0),
        direction=np.int64(1),
        volume_traded=np.int64(10_000),
        adv=np.int64(1_000_000),
        volatility=np.float64(0.02),
        eta=np.float64(0.5),
    )
    # same as the base case: 100.1
    assert result == pytest.approx(100.1, rel=1e-12)


@pytest.mark.parametrize(
    "name", ["price", "direction", "volume_traded", "adv", "volatility", "eta"]
)
@pytest.mark.parametrize(
    "bad", [np.array([1.0, 1.0]), [1.0], "1", None, 1 + 1j]
)
def test_non_real_scalar_raises_type_error(name, bad):
    with pytest.raises(TypeError):
        call(**{name: bad})


@pytest.mark.parametrize(
    "name, bad",
    [
        ("price", 0.0),
        ("price", -100.0),
        ("direction", 0),
        ("direction", 2),
        ("direction", -2),
        ("direction", 0.5),
        ("volume_traded", -1.0),
        ("adv", 0.0),
        ("adv", -1.0),
        ("volatility", -0.01),
        ("eta", -0.1),
    ],
)
def test_out_of_range_raises_value_error(name, bad):
    with pytest.raises(ValueError):
        call(**{name: bad})


# LOOKS WRONG: the square-root term is called "familiar from the Almgren-Chriss literature", but I would expect it to be attributed to the empirical square-root law, because the Almgren-Chriss (2000) model uses linear impact and Almgren et al. (2005) estimated a 3/5 power for temporary impact.

# NOT SETTLED: the numerical value of DEFAULT_SQRT_IMPACT_ETA is not given, so only its use as the default is tested; what value is intended, and from which calibration or source?
