"""Tests for Backtesting.handle_similar_order.

The documentation states only that the method handles a similar order for the
given trade and returns a bool. It does not say what True or False means, what
counts as "similar", or what "handle" does. These tests therefore check the
return type and that an unrelated trade is left alone. Passing them is NOT
evidence that the method's decision or side effects are correct.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from freqtrade.optimize.backtesting import Backtesting
from freqtrade.persistence import LocalTrade, Order


NOW = datetime(2024, 1, 2, 12, 0, tzinfo=timezone.utc)
PRICE = 100.0
AMOUNT = 2.0


def make_order(side, price, amount, order_id):
    return Order(
        ft_order_side=side,
        ft_pair="ETH/USDT",
        ft_is_open=True,
        ft_amount=amount,
        ft_price=price,
        order_id=order_id,
        symbol="ETH/USDT",
        order_type="limit",
        side=side,
        price=price,
        amount=amount,
        filled=0.0,
        remaining=amount,
        status="open",
        order_date=NOW - timedelta(minutes=5),
    )


def make_trade(is_short=False):
    return LocalTrade(
        pair="ETH/USDT",
        open_rate=PRICE,
        amount=AMOUNT,
        stake_amount=200.0,  # 100 price * 2 amount / 1 leverage
        open_date=NOW - timedelta(hours=1),
        fee_open=0.001,
        fee_close=0.001,
        exchange="binance",
        is_short=is_short,
        leverage=1.0,
    )


def call(trade, price, amount, side):
    # A stand-in for self avoids building an exchange, which would need network.
    return Backtesting.handle_similar_order(MagicMock(), trade, price, amount, side, NOW)


@pytest.mark.parametrize("is_short,side", [(False, "sell"), (True, "buy")])
def test_returns_bool_without_orders(is_short, side):
    result = call(make_trade(is_short), PRICE, AMOUNT, side)
    assert isinstance(result, bool)


@pytest.mark.parametrize("is_short,side", [(False, "sell"), (True, "buy")])
@pytest.mark.parametrize(
    "price,amount",
    [
        (PRICE, AMOUNT),  # same as the open order
        (150.0, AMOUNT),  # price differs by 50%
        (PRICE, 1.0),  # amount differs by 50%
    ],
)
def test_returns_bool_with_open_order(is_short, side, price, amount):
    trade = make_trade(is_short)
    trade.orders.append(make_order(side, PRICE, AMOUNT, "order-1"))

    result = call(trade, price, amount, side)

    assert isinstance(result, bool)


def test_other_trade_is_not_modified():
    given = make_trade()
    given.orders.append(make_order("sell", PRICE, AMOUNT, "order-1"))
    other = make_trade()
    other_order = make_order("sell", PRICE, AMOUNT, "order-2")
    other.orders.append(other_order)

    call(given, 150.0, AMOUNT, "sell")

    assert other.orders == [other_order]
    assert other_order.ft_is_open is True
    assert other_order.status == "open"
    assert other_order.price == PRICE  # unchanged input value, 100.0
    assert other_order.amount == AMOUNT  # unchanged input value, 2.0


# NOT SETTLED: the meaning of the returned bool and the handling are unstated; does True mean a similar order exists and is kept, and should a non-similar open order be cancelled, replaced or left?
# NOT SETTLED: "similar" is undefined; must side, price and amount match exactly, or within what tolerance (for example after exchange precision rounding)?
