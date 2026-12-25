from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(
    is_short=False,
    leverage=1.0,
    fee=0.001,
    trading_mode=TradingMode.SPOT,
    open_rate=100.0,
    amount=2.0,
    funding_fees=0.0,
    interest_rate=0.0,
):
    open_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    trade = LocalTrade(
        id=1,
        exchange="binance",
        pair="ETH/USDT",
        base_currency="ETH",
        stake_currency="USDT",
        open_rate=open_rate,
        amount=amount,
        stake_amount=amount * open_rate / leverage,
        open_date=open_date,
        fee_open=fee,
        fee_close=fee,
        is_open=True,
        is_short=is_short,
        leverage=leverage,
        trading_mode=trading_mode,
        funding_fees=funding_fees,
        interest_rate=interest_rate,
    )
    # A fixed close date keeps any time-dependent cost deterministic
    trade.close_date = open_date + timedelta(hours=10)
    trade.recalc_open_trade_value()
    return trade


def assert_round_trip(trade, roi):
    rate = trade.calc_close_rate_for_roi(roi)
    assert np.isfinite(rate)
    assert rate > 0
    # The docstring requires agreement with calc_profit_ratio, so the ratio at rate is roi
    assert trade.calc_profit_ratio(rate) == pytest.approx(roi, abs=1e-6)


@pytest.mark.parametrize("roi", [-0.2, -0.05, 0.0, 0.05, 0.5])
@pytest.mark.parametrize("fee", [0.0, 0.001, 0.01])
def test_round_trip_spot_long(roi, fee):
    assert_round_trip(make_trade(fee=fee), roi)


@pytest.mark.parametrize("roi", [-0.2, -0.05, 0.0, 0.05, 0.5])
@pytest.mark.parametrize("leverage", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("is_short", [False, True])
def test_round_trip_futures(roi, leverage, is_short):
    trade = make_trade(is_short=is_short, leverage=leverage, trading_mode=TradingMode.FUTURES)
    assert_round_trip(trade, roi)


@pytest.mark.parametrize("funding_fees", [-3.0, 3.0])
@pytest.mark.parametrize("is_short", [False, True])
def test_round_trip_futures_with_funding_fees(funding_fees, is_short):
    trade = make_trade(
        is_short=is_short,
        leverage=3.0,
        trading_mode=TradingMode.FUTURES,
        funding_fees=funding_fees,
    )
    assert_round_trip(trade, 0.1)


@pytest.mark.parametrize("roi", [-0.1, 0.0, 0.1])
@pytest.mark.parametrize("is_short", [False, True])
def test_round_trip_margin_with_interest(roi, is_short):
    trade = make_trade(
        is_short=is_short,
        leverage=3.0,
        trading_mode=TradingMode.MARGIN,
        interest_rate=0.0005,
    )
    assert_round_trip(trade, roi)


@pytest.mark.parametrize("open_rate, amount", [(0.00002, 1_000_000.0), (50_000.0, 0.01)])
def test_round_trip_different_price_scales(open_rate, amount):
    assert_round_trip(make_trade(open_rate=open_rate, amount=amount), 0.05)


@pytest.mark.parametrize("roi, expected", [
    (0.0, 100.0),   # break-even without costs: close = open = 100
    (0.1, 110.0),   # gain of 10% of 100 = 10, so 100 + 10
    (-0.1, 90.0),   # loss of 10% of 100 = 10, so 100 - 10
])
def test_value_spot_long_without_costs(roi, expected):
    trade = make_trade(fee=0.0)
    assert trade.calc_close_rate_for_roi(roi) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("roi, expected", [
    (0.0, 100.0),   # break-even without costs: close = open = 100
    (0.1, 90.0),    # short gains when price falls: 100 - 10% of 100
    (-0.1, 110.0),  # short loses when price rises: 100 + 10% of 100
])
def test_value_unleveraged_short_without_costs(roi, expected):
    trade = make_trade(is_short=True, fee=0.0, trading_mode=TradingMode.FUTURES)
    assert trade.calc_close_rate_for_roi(roi) == pytest.approx(expected, rel=1e-7)


def test_long_rate_increases_with_target_roi():
    trade = make_trade()
    rates = [trade.calc_close_rate_for_roi(r) for r in (-0.1, 0.0, 0.1, 0.2)]
    assert np.all(np.diff(rates) > 0)


def test_short_rate_decreases_with_target_roi():
    trade = make_trade(is_short=True, trading_mode=TradingMode.FUTURES)
    rates = [trade.calc_close_rate_for_roi(r) for r in (-0.1, 0.0, 0.1, 0.2)]
    assert np.all(np.diff(rates) < 0)


def test_long_break_even_covers_fees():
    # Fees are a cost, so a long must sell above its open rate of 100 to break even
    assert make_trade(fee=0.01).calc_close_rate_for_roi(0.0) > 100.0


def test_short_break_even_covers_fees():
    # Fees are a cost, so a short must buy back below its open rate of 100 to break even
    trade = make_trade(is_short=True, fee=0.01, trading_mode=TradingMode.FUTURES)
    assert trade.calc_close_rate_for_roi(0.0) < 100.0


# NOT SETTLED: The ROI (profit ratio) has no formula, so leveraged and fee-inclusive values are only checked by round trip; what are its numerator and denominator, including how leverage, fees, interest and funding enter?
