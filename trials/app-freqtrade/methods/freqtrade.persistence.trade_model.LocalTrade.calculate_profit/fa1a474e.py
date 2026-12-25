import pytest
from datetime import datetime, timezone

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(is_short=False, fee=0.001, leverage=1.0):
    # Futures with zero funding fees, so only trading fees affect the profit.
    return LocalTrade(
        exchange="binance",
        pair="ETH/USDT:USDT",
        base_currency="ETH",
        stake_currency="USDT",
        open_rate=100.0,
        amount=5.0,
        stake_amount=500.0 / leverage,
        max_stake_amount=500.0 / leverage,
        fee_open=fee,
        fee_close=fee,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_open=True,
        is_short=is_short,
        leverage=leverage,
        trading_mode=TradingMode.FUTURES,
        funding_fees=0.0,
    )


@pytest.mark.parametrize(
    "is_short,rate,expected",
    [
        # long: 5*110*0.999 - 5*100*1.001 = 549.45 - 500.5 = 48.95
        (False, 110.0, 48.95),
        # long: 5*90*0.999 - 500.5 = 449.55 - 500.5 = -50.95
        (False, 90.0, -50.95),
        # short: 5*100*0.999 - 5*90*1.001 = 499.5 - 450.45 = 49.05
        (True, 90.0, 49.05),
        # short: 499.5 - 5*110*1.001 = 499.5 - 550.55 = -51.05
        (True, 110.0, -51.05),
    ],
)
def test_absolute_profit_includes_fees(is_short, rate, expected):
    result = make_trade(is_short=is_short).calculate_profit(rate)
    assert result.profit_abs == pytest.approx(expected)


@pytest.mark.parametrize(
    "is_short,expected",
    [
        # long: 500*0.999 - 500*1.001 = -1.0
        (False, -1.0),
        # short: 500*0.999 - 500*1.001 = -1.0
        (True, -1.0),
    ],
)
def test_unchanged_price_loses_the_fees(is_short, expected):
    result = make_trade(is_short=is_short).calculate_profit(100.0)
    assert result.profit_abs == pytest.approx(expected)
    assert result.profit_ratio < 0


@pytest.mark.parametrize(
    "is_short,rate,sign",
    [
        (False, 110.0, 1),  # long gains when price rises
        (False, 90.0, -1),  # long loses when price falls
        (True, 90.0, 1),  # short gains when price falls
        (True, 110.0, -1),  # short loses when price rises
    ],
)
def test_ratio_sign_follows_profit(is_short, rate, sign):
    result = make_trade(is_short=is_short).calculate_profit(rate)
    assert result.profit_ratio * sign > 0
    assert result.total_profit_ratio * sign > 0


def test_total_equals_absolute_without_realized_profit():
    result = make_trade().calculate_profit(110.0)
    # no partial exits, so total = 549.45 - 500.5 = 48.95
    assert result.total_profit == pytest.approx(48.95)


def test_leverage_does_not_multiply_absolute_profit():
    result = make_trade(leverage=3.0).calculate_profit(110.0)
    # amount is already the position size: 549.45 - 500.5 = 48.95
    assert result.profit_abs == pytest.approx(48.95)


def test_explicit_amount_uses_trade_open_rate():
    result = make_trade().calculate_profit(110.0, amount=2.0)
    # 2*110*0.999 - 2*100*1.001 = 219.78 - 200.2 = 19.58
    assert result.profit_abs == pytest.approx(19.58)


def test_explicit_open_rate_uses_trade_amount():
    result = make_trade().calculate_profit(110.0, open_rate=80.0)
    # 5*110*0.999 - 5*80*1.001 = 549.45 - 400.4 = 149.05
    assert result.profit_abs == pytest.approx(149.05)


def test_explicit_amount_and_open_rate():
    result = make_trade().calculate_profit(110.0, amount=2.0, open_rate=80.0)
    # 2*110*0.999 - 2*80*1.001 = 219.78 - 160.16 = 59.62
    assert result.profit_abs == pytest.approx(59.62)


def test_explicit_defaults_match_omitted_arguments():
    trade = make_trade()
    implicit = trade.calculate_profit(110.0)
    explicit = trade.calculate_profit(110.0, amount=5.0, open_rate=100.0)
    # both: 549.45 - 500.5 = 48.95
    assert explicit.profit_abs == pytest.approx(implicit.profit_abs)
    assert explicit.profit_ratio == pytest.approx(implicit.profit_ratio)


# NOT SETTLED: total profit and total profit ratio have no formula, so does the total add realized_profit, and which stake is the total ratio divided by?
# NOT SETTLED: the profit ratio has no formula, so is it relative to the open value or the stake, and is it multiplied by leverage?
