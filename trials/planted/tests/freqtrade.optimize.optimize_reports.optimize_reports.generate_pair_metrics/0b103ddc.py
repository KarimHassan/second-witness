from datetime import datetime, timezone

import numpy as np
import pytest
from pandas import DataFrame, Timedelta, Timestamp
from pandas.testing import assert_frame_equal

from freqtrade.optimize.optimize_reports.optimize_reports import generate_pair_metrics


PAIRS = ["ETH/USDT", "BTC/USDT"]
MIN_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)
MAX_DATE = datetime(2024, 1, 11, tzinfo=timezone.utc)


def make_results(trades):
    """Build a backtest results frame from (pair, profit_ratio, profit_abs) tuples."""
    rows = []
    for i, (pair, ratio, profit) in enumerate(trades):
        opened = Timestamp("2024-01-02", tz="UTC") + Timedelta(days=i)
        rows.append({
            "pair": pair,
            "profit_ratio": ratio,
            "profit_abs": profit,
            "stake_amount": 100.0,
            "max_stake_amount": 100.0,
            "open_date": opened,
            "close_date": opened + Timedelta(minutes=60),
            "trade_duration": 60,
            "is_open": False,
            "exit_reason": "roi",
        })
    return DataFrame(rows)


def base_trades():
    return [
        ("ETH/USDT", 0.10, 10.0),
        ("ETH/USDT", -0.05, -5.0),
        ("BTC/USDT", 0.02, 2.0),
    ]


def run(results, pairlist=PAIRS):
    return generate_pair_metrics(
        pairlist=list(pairlist),
        stake_currency="USDT",
        starting_balance=1000.0,
        results=results,
        min_date=MIN_DATE,
        max_date=MAX_DATE,
    )


def rows_for(output, pair):
    # The dictionary key holding the pair name is not documented, so match on values.
    return [
        row for row in output
        if any(isinstance(value, str) and value == pair for value in row.values())
    ]


def row_for(output, pair):
    matches = rows_for(output, pair)
    assert len(matches) == 1
    return matches[0]


def assert_same_row(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], (float, np.floating)):
            assert left[key] == pytest.approx(right[key], nan_ok=True), key
        else:
            assert left[key] == right[key], key


def test_returns_list_of_dicts():
    output = run(make_results(base_trades()))

    assert isinstance(output, list)
    assert all(isinstance(row, dict) for row in output)


@pytest.mark.parametrize("pair", PAIRS)
def test_each_traded_pair_has_exactly_one_entry(pair):
    output = run(make_results(base_trades()))

    # ETH/USDT has 2 trades and BTC/USDT has 1, but each is 1 pair, so 1 entry each
    assert len(rows_for(output, pair)) == 1


def test_pair_metrics_do_not_depend_on_other_pairs_trades():
    changed = base_trades()
    changed[2] = ("BTC/USDT", -0.50, -50.0)

    before = row_for(run(make_results(base_trades())), "ETH/USDT")
    after = row_for(run(make_results(changed)), "ETH/USDT")

    # ETH/USDT trades are identical in both runs: +10 - 5 in each
    assert_same_row(before, after)


def test_pair_metrics_reflect_that_pairs_trades():
    changed = base_trades()
    changed[2] = ("BTC/USDT", -0.50, -50.0)

    before = row_for(run(make_results(base_trades())), "BTC/USDT")
    after = row_for(run(make_results(changed)), "BTC/USDT")

    # BTC/USDT changes from a +2 gain to a -50 loss, so its metrics must differ
    assert before != after


def test_input_results_are_not_modified():
    results = make_results(base_trades())
    original = results.copy(deep=True)

    run(results)

    # Generating a report returns new data; the backtest data stays as given
    assert_frame_equal(results, original)


# LOOKS WRONG: skip_nan is described as 'Print "left open" open trades', expected a description of which NaN entries are omitted from the returned list, since the name says "skip" and the function returns data rather than printing.
# LOOKS WRONG: stake_currency is "used to correctly name headers", expected a statement of how it affects the returned dictionaries, since the documented return value has no headers.
# LOOKS WRONG: the parameter list omits min_date and max_date, expected both to be described, since the signature requires them.
# NOT SETTLED: the metrics are not named or defined, so which dictionary keys are returned, and what formulas, units (ratio or percent) and day count do any ratios or yearly figures use?
# NOT SETTLED: with skip_nan=False, should a pair in pairlist with no trades get an entry, and should the list also include a total entry across all pairs?
