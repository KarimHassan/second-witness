import io

import pytest
from rich.console import Console

from freqtrade.optimize.hyperopt.hyperopt_output import HyperoptOutput


def _config():
    return {"stake_currency": "USDT", "stake_amount": 100, "dry_run_wallet": 1000}


def _result(epoch, is_best=False):
    # The documentation gives no schema; these are the usual hyperopt epoch fields.
    return {
        "current_epoch": epoch,
        "is_initial_point": False,
        "is_random": False,
        "is_best": is_best,
        "loss": 1.25,
        "results_metrics": {
            "total_trades": 10,
            "trade_count_long": 10,
            "trade_count_short": 0,
            "wins": 6,
            "draws": 1,
            "losses": 3,
            "winrate": 0.6,  # 6 wins / 10 trades
            "profit_mean": 0.01,
            "profit_median": 0.01,
            "profit_total": 0.01,  # 10 USDT / 1000 USDT
            "profit_total_abs": 10.0,  # 10 trades * 100 USDT * 0.01
            "holding_avg": "1:00:00",
            "holding_avg_s": 3600,  # 1 h * 3600 s
            "max_drawdown": 0.005,
            "max_drawdown_abs": 5.0,
            "max_drawdown_account": 0.005,  # 5 USDT / 1000 USDT
        },
    }


def _render(output):
    buffer = io.StringIO()
    # Very wide console, so that one table row is not wrapped onto several lines.
    console = Console(file=buffer, width=500, color_system=None)
    output.print(console, print_colorized=False)
    return [line for line in buffer.getvalue().splitlines() if line.strip()]


def _lines_after(*batches, highlight_best=False):
    output = HyperoptOutput()
    for batch in batches:
        output.add_data(_config(), batch, 100, highlight_best)
    return len(_render(output))


def test_add_data_returns_none():
    output = HyperoptOutput()
    assert output.add_data(_config(), [_result(1)], 100, False) is None


def test_single_row_is_added():
    output = HyperoptOutput()
    before = len(_render(output))
    output.add_data(_config(), [_result(1)], 100, False)
    assert len(_render(output)) > before


@pytest.mark.parametrize("count", [2, 3, 7])
def test_multiple_rows_are_all_added(count):
    one = _lines_after([_result(1)])
    many = _lines_after([_result(i) for i in range(1, count + 1)])
    assert many - one == count - 1  # count rows minus the 1 baseline row


def test_successive_calls_accumulate_rows():
    one = _lines_after([_result(1)])
    three = _lines_after([_result(1)], [_result(2)], [_result(3)])
    assert three - one == 2  # 3 rows - 1 row


def test_batched_and_separate_calls_add_same_number_of_rows():
    batched = _lines_after([_result(1), _result(2)])
    separate = _lines_after([_result(1)], [_result(2)])
    assert batched == separate  # 2 rows either way


@pytest.mark.parametrize("highlight_best", [False, True])
def test_highlight_flag_does_not_drop_rows(highlight_best):
    one = _lines_after([_result(1, True)], highlight_best=highlight_best)
    two = _lines_after(
        [_result(1, True), _result(2, False)], highlight_best=highlight_best
    )
    assert two - one == 1  # 2 rows - 1 row


# NOT SETTLED: the keys and units of each `results` entry are not given; which fields must it contain, and are profit and drawdown values ratios or percentages?
# NOT SETTLED: `highlight_best` is not described; which rows does it highlight, and how?
