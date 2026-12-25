import numpy as np
import pytest
from datetime import datetime, timezone

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(is_short=False, fee_open=0.0, fee_close=0.0, leverage=1.0,
               trading_mode=None):
    if trading_mode is None:
        trading_mode = TradingMode.FUTURES if is_short else TradingMode.SPOT
    return LocalTrade(
        pair="ETH/USDT",
        base_currency="ETH",
        stake_currency="USDT",
        exchange="binance",
        open_rate=100.0,
        amount=10.0,
        stake_amount=1000.0 / leverage,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        fee_open=fee_open,
        fee_close=fee_close,
        is_short=is_short,
        leverage=leverage,
        trading_mode=trading_mode,
        interest_rate=0.0,
        funding_fees=0.0,
    )


def approx(value):
    return pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("rate, expected", [
    (110.0, 100.0),   # 10 * (110 - 100) = 100
    (90.0, -100.0),   # 10 * (90 - 100) = -100
    (100.0, 0.0),     # 10 * (100 - 100) = 0
])
def test_long_profit_without_fees(rate, expected):
    assert make_trade().calc_profit(rate) == approx(expected)


@pytest.mark.parametrize("rate, expected", [
    (90.0, 100.0),    # 10 * (100 - 90) = 100
    (110.0, -100.0),  # 10 * (100 - 110) = -100
    (100.0, 0.0),     # 10 * (100 - 100) = 0
])
def test_short_profit_without_fees(rate, expected):
    assert make_trade(is_short=True).calc_profit(rate) == approx(expected)


@pytest.mark.parametrize("rate, expected", [
    (110.0, 79.0),    # 10*110*0.99 - 10*100*1.01 = 1089 - 1010 = 79
    (90.0, -119.0),   # 10*90*0.99 - 1010 = 891 - 1010 = -119
    (100.0, -20.0),   # 10*100*0.99 - 1010 = 990 - 1010 = -20
])
def test_long_profit_includes_fees(rate, expected):
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    assert trade.calc_profit(rate) == approx(expected)


@pytest.mark.parametrize("rate, expected", [
    (90.0, 81.0),     # 10*100*0.99 - 10*90*1.01 = 990 - 909 = 81
    (110.0, -121.0),  # 990 - 10*110*1.01 = 990 - 1111 = -121
    (100.0, -20.0),   # 990 - 10*100*1.01 = 990 - 1010 = -20
])
def test_short_profit_includes_fees(rate, expected):
    trade = make_trade(is_short=True, fee_open=0.01, fee_close=0.01)
    assert trade.calc_profit(rate) == approx(expected)


def test_open_and_close_fees_applied_to_their_own_side():
    trade = make_trade(fee_open=0.001, fee_close=0.002)
    # 10*110*0.998 - 10*100*1.001 = 1097.8 - 1001 = 96.8
    assert trade.calc_profit(110.0) == approx(96.8)


def test_amount_overrides_trade_amount():
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    # 4*110*0.99 - 4*100*1.01 = 435.6 - 404 = 31.6
    assert trade.calc_profit(110.0, amount=4.0) == approx(31.6)


def test_open_rate_overrides_trade_open_rate():
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    # 10*110*0.99 - 10*50*1.01 = 1089 - 505 = 584
    assert trade.calc_profit(110.0, open_rate=50.0) == approx(584.0)


def test_amount_and_open_rate_override_together():
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    # 4*110*0.99 - 4*50*1.01 = 435.6 - 202 = 233.6
    assert trade.calc_profit(110.0, amount=4.0, open_rate=50.0) == approx(233.6)


def test_short_amount_and_open_rate_override_together():
    trade = make_trade(is_short=True, fee_open=0.01, fee_close=0.01)
    # 4*120*0.99 - 4*90*1.01 = 475.2 - 363.6 = 111.6
    assert trade.calc_profit(90.0, amount=4.0, open_rate=120.0) == approx(111.6)


def test_explicit_defaults_match_omitted_arguments():
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    # 1089 - 1010 = 79
    assert trade.calc_profit(110.0, amount=10.0, open_rate=100.0) == approx(79.0)
    assert trade.calc_profit(110.0) == approx(79.0)


def test_overrides_do_not_persist():
    trade = make_trade()
    trade.calc_profit(110.0, amount=4.0, open_rate=50.0)
    # 10 * (110 - 100) = 100
    assert trade.calc_profit(110.0) == approx(100.0)
    assert trade.amount == 10.0
    assert trade.open_rate == 100.0


@pytest.mark.parametrize("is_short, rate", [(False, 110.0), (True, 90.0)])
def test_leverage_does_not_multiply_absolute_profit(is_short, rate):
    trade = make_trade(is_short=is_short, leverage=5.0,
                       trading_mode=TradingMode.FUTURES)
    # amount is the full position: 10 * |110 or 90 - 100| = 100
    assert trade.calc_profit(rate) == approx(100.0)


def test_profit_is_linear_in_rate():
    trade = make_trade(fee_open=0.01, fee_close=0.01)
    rates = np.array([80.0, 100.0, 120.0])
    profits = np.array([trade.calc_profit(float(r)) for r in rates])
    # 10*rate*0.99 - 1010 -> 792-1010=-218, 990-1010=-20, 1188-1010=178
    np.testing.assert_allclose(profits, [-218.0, -20.0, 178.0], atol=1e-6)

# NOT SETTLED: partial exits and `realized_profit`; should `calc_profit` return only the profit on the given `amount`, or add profit already realized?
# NOT SETTLED: funding fees and margin interest; are they included, with what sign, and how are they apportioned when `amount` differs from `trade.amount`?
