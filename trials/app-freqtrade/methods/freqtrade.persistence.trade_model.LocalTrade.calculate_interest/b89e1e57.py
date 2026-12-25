import math
from datetime import datetime, timedelta, timezone

import pytest

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(trading_mode, is_short, leverage, interest_rate=0.0005, exchange="binance"):
    return LocalTrade(
        pair="ETH/BTC",
        base_currency="ETH",
        stake_currency="BTC",
        exchange=exchange,
        open_rate=2.0,
        amount=30.0,
        stake_amount=60.0 / leverage,  # 30 * 2.0 / leverage
        open_date=datetime.now(timezone.utc) - timedelta(days=1),
        fee_open=0.001,
        fee_close=0.001,
        is_short=is_short,
        leverage=leverage,
        interest_rate=interest_rate,
        trading_mode=trading_mode,
    )


@pytest.mark.parametrize(
    "trading_mode,is_short,leverage",
    [
        (TradingMode.SPOT, False, 1.0),
        (TradingMode.FUTURES, False, 3.0),
        (TradingMode.FUTURES, True, 3.0),
    ],
)
def test_no_interest_outside_margin_trading(trading_mode, is_short, leverage):
    trade = make_trade(trading_mode, is_short, leverage)
    # interest is only applicable to margin trading, so the amount is 0
    assert float(str(trade.calculate_interest())) == 0.0


@pytest.mark.parametrize("exchange", ["binance", "kraken"])
def test_no_interest_on_unleveraged_margin_long(exchange):
    trade = make_trade(TradingMode.MARGIN, False, 1.0, exchange=exchange)
    # nothing is borrowed, so interest = 0
    assert float(str(trade.calculate_interest())) == 0.0


@pytest.mark.parametrize("exchange", ["binance", "kraken"])
@pytest.mark.parametrize("is_short,leverage", [(False, 3.0), (True, 1.0), (True, 3.0)])
def test_borrowing_on_margin_accrues_positive_interest(exchange, is_short, leverage):
    trade = make_trade(TradingMode.MARGIN, is_short, leverage, exchange=exchange)
    interest = float(str(trade.calculate_interest()))
    # borrowed > 0, rate > 0 and 1 day elapsed, so interest is finite and > 0
    assert math.isfinite(interest)
    assert interest > 0.0


# NOT SETTLED: the interest formula is not given, so no amount is tested for margin borrowing; what principal, per-period rate, time unit, rounding of partial periods and exchange-specific charges should be used?
