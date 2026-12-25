import math
from datetime import datetime, timezone

import pytest

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(**overrides):
    params = {
        "id": 1,
        "pair": "ETH/USDT",
        "base_currency": "ETH",
        "stake_currency": "USDT",
        "exchange": "binance",
        "open_rate": 100.0,
        "amount": 2.0,
        "stake_amount": 200.0,  # 2.0 * 100.0 = 200.0
        "fee_open": 0.001,
        "fee_close": 0.001,
        "open_date": datetime(2024, 1, 1, tzinfo=timezone.utc),
        "is_open": True,
        "is_short": False,
        "leverage": 1.0,
        "trading_mode": TradingMode.SPOT,
    }
    params.update(overrides)
    return LocalTrade(**params)


def make_short(**overrides):
    params = {
        "is_short": True,
        "trading_mode": TradingMode.FUTURES,
        "funding_fees": 0.0,
    }
    params.update(overrides)
    return make_trade(**params)


def test_returns_finite_float():
    result = make_trade().calc_profit_ratio(110.0)
    assert isinstance(result, float)
    assert math.isfinite(result)


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_unchanged_price_without_fees_is_zero(factory):
    trade = factory(fee_open=0.0, fee_close=0.0)
    # open 100, close 100, no fees, no funding: profit = 0, so ratio = 0
    assert trade.calc_profit_ratio(100.0) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_unchanged_price_with_fees_is_a_loss(factory):
    # no price gain, fees paid on both sides: ratio < 0
    assert factory().calc_profit_ratio(100.0) < 0


@pytest.mark.parametrize("fee_side", ["fee_open", "fee_close"])
@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_each_fee_reduces_ratio(factory, fee_side):
    no_fees = {"fee_open": 0.0, "fee_close": 0.0}
    with_one_fee = {**no_fees, fee_side: 0.01}
    free = factory(**no_fees).calc_profit_ratio(100.0)
    charged = factory(**with_one_fee).calc_profit_ratio(100.0)
    # the fee is a cost, so the charged ratio is lower than the free one
    assert charged < free


def test_long_sign_follows_price():
    trade = make_trade()
    # +10% move exceeds about 0.2% total fees: gain
    assert trade.calc_profit_ratio(110.0) > 0
    # -10% move: loss
    assert trade.calc_profit_ratio(90.0) < 0


def test_short_sign_is_opposite_to_price():
    trade = make_short()
    # short gains when price falls 10%, loses when it rises 10%
    assert trade.calc_profit_ratio(90.0) > 0
    assert trade.calc_profit_ratio(110.0) < 0


def test_long_ratio_increases_with_rate():
    trade = make_trade()
    results = [trade.calc_profit_ratio(rate) for rate in (80.0, 100.0, 120.0)]
    assert results[0] < results[1] < results[2]


def test_short_ratio_decreases_with_rate():
    trade = make_short()
    results = [trade.calc_profit_ratio(rate) for rate in (80.0, 100.0, 120.0)]
    assert results[0] > results[1] > results[2]


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_amount_defaults_to_trade_amount(factory):
    trade = factory()
    # amount=None must use trade.amount = 2.0
    assert trade.calc_profit_ratio(110.0) == pytest.approx(
        trade.calc_profit_ratio(110.0, amount=2.0)
    )


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_open_rate_defaults_to_trade_open_rate(factory):
    trade = factory()
    # open_rate=None must use self.open_rate = 100.0
    assert trade.calc_profit_ratio(110.0) == pytest.approx(
        trade.calc_profit_ratio(110.0, open_rate=100.0)
    )


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_explicit_open_rate_is_used(factory):
    trade = factory()
    reference = factory(open_rate=50.0, stake_amount=100.0)  # 2.0 * 50 = 100
    # passing open_rate=50 must match a trade opened at 50
    assert trade.calc_profit_ratio(55.0, open_rate=50.0) == pytest.approx(
        reference.calc_profit_ratio(55.0)
    )


@pytest.mark.parametrize("factory", [make_trade, make_short])
def test_explicit_amount_is_used(factory):
    trade = factory()
    reference = factory(amount=1.0, stake_amount=100.0)  # 1.0 * 100 = 100
    # passing amount=1 must match a trade holding 1
    assert trade.calc_profit_ratio(110.0, amount=1.0) == pytest.approx(
        reference.calc_profit_ratio(110.0)
    )


# NOT SETTLED: No formula is given for the ratio. Is the denominator the opening value with or without the entry fee (or the stake), and does leverage multiply the result?
# NOT SETTLED: The documentation says "including fee" only. Should margin interest and futures funding fees also be included in the ratio?
