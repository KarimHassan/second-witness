from datetime import datetime, timezone

import pytest

from freqtrade.persistence.trade_model import LocalTrade, Order


PAIR = "ETH/USDT"


def make_trade(is_short=False):
    trade = LocalTrade(
        pair=PAIR,
        exchange="binance",
        is_short=is_short,
        open_rate=100.0,
        amount=1.0,
        stake_amount=100.0,
        fee_open=0.001,
        fee_close=0.001,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    trade.orders = []
    return trade


def make_order(number, side, status="canceled", filled=0.0, is_open=False):
    return Order(
        order_id=f"order-{number}",
        ft_order_side=side,
        ft_pair=PAIR,
        ft_is_open=is_open,
        ft_amount=1.0,
        ft_price=100.0,
        side="sell" if side == "stoploss" else side,
        symbol=PAIR,
        order_type="limit",
        status=status,
        price=100.0,
        amount=1.0,
        filled=filled,
        remaining=1.0 - filled,
        order_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


def test_no_orders_gives_zero():
    trade = make_trade()

    # no orders -> 0 canceled entries
    assert trade.fully_canceled_entry_order_count == 0


@pytest.mark.parametrize("is_short, entry_side", [(False, "buy"), (True, "sell")])
def test_single_unfilled_canceled_entry_is_counted(is_short, entry_side):
    trade = make_trade(is_short)
    trade.orders = [make_order(1, entry_side)]

    # 1 canceled entry with filled 0 -> 1
    assert trade.fully_canceled_entry_order_count == 1


@pytest.mark.parametrize("is_short, entry_side", [(False, "buy"), (True, "sell")])
def test_every_unfilled_canceled_entry_is_counted(is_short, entry_side):
    trade = make_trade(is_short)
    trade.orders = [make_order(i, entry_side) for i in range(3)]

    # 1 + 1 + 1 = 3
    assert trade.fully_canceled_entry_order_count == 3


@pytest.mark.parametrize("is_short, exit_side", [(False, "sell"), (True, "buy")])
def test_canceled_exit_orders_are_not_counted(is_short, exit_side):
    trade = make_trade(is_short)
    trade.orders = [make_order(1, exit_side), make_order(2, exit_side)]

    # 0 entries + 2 exits (ignored) -> 0
    assert trade.fully_canceled_entry_order_count == 0


def test_canceled_stoploss_order_is_not_counted():
    trade = make_trade()
    trade.orders = [make_order(1, "stoploss")]

    # a stoploss order is not an entry -> 0
    assert trade.fully_canceled_entry_order_count == 0


@pytest.mark.parametrize("filled", [0.25, 0.5, 0.99])
def test_partially_filled_canceled_entry_is_not_counted(filled):
    trade = make_trade()
    trade.orders = [make_order(1, "buy", filled=filled)]

    # filled > 0 means not fully canceled -> 0
    assert trade.fully_canceled_entry_order_count == 0


def test_filled_closed_entry_is_not_counted():
    trade = make_trade()
    trade.orders = [make_order(1, "buy", status="closed", filled=1.0)]

    # successful entry -> 0
    assert trade.fully_canceled_entry_order_count == 0


def test_open_entry_is_not_counted():
    trade = make_trade()
    trade.orders = [make_order(1, "buy", status="open", is_open=True)]

    # still open, not canceled -> 0
    assert trade.fully_canceled_entry_order_count == 0


@pytest.mark.parametrize("is_short, entry_side, exit_side", [
    (False, "buy", "sell"),
    (True, "sell", "buy"),
])
def test_mixed_order_history(is_short, entry_side, exit_side):
    trade = make_trade(is_short)
    trade.orders = [
        make_order(1, entry_side),                                # counts
        make_order(2, entry_side, status="closed", filled=1.0),   # filled
        make_order(3, entry_side, filled=0.5),                    # partial
        make_order(4, exit_side),                                 # exit
        make_order(5, entry_side),                                # counts
        make_order(6, entry_side, status="open", is_open=True),   # open
    ]

    # orders 1 and 5 -> 1 + 1 = 2
    assert trade.fully_canceled_entry_order_count == 2


# LOOKS WRONG: the docstring says "failed exiting orders" and "assumes full exits", I would expect fully canceled entry orders, because the property is named fully_canceled_entry_order_count (the text seems copied from canceled_exit_order_count; these tests follow the name).

# NOT SETTLED: should an entry order with nothing filled and status "expired" or "rejected" count as fully canceled, or only status "canceled"?
