import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import combine_dataframes_by_column


def _frame(close, open_=None, volume=None):
    # All frames share the same dates, carried both as the "date" column and
    # as the index, so no test depends on how rows are aligned.
    dates = pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC")
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close + 100.0 if open_ is None else np.asarray(open_, dtype=float),
            "close": close,
            "volume": close + 1000.0 if volume is None else np.asarray(volume, dtype=float),
        },
        index=dates,
    )


def test_default_column_is_close_and_renamed_to_keys():
    data = {
        "ETH/BTC": _frame([1.0, 2.0, 3.0]),
        "XRP/BTC": _frame([4.0, 5.0, 6.0]),
    }
    result = combine_dataframes_by_column(data)

    assert isinstance(result, pd.DataFrame)
    # one column per dict key: 2 keys -> 2 columns
    assert len(result.columns) == 2
    assert set(result.columns) == {"ETH/BTC", "XRP/BTC"}
    # 3 shared dates -> 3 rows
    assert len(result) == 3
    # ETH/BTC close copied unchanged: 1, 2, 3
    np.testing.assert_array_equal(result["ETH/BTC"].to_numpy(), [1.0, 2.0, 3.0])
    # XRP/BTC close copied unchanged: 4, 5, 6
    np.testing.assert_array_equal(result["XRP/BTC"].to_numpy(), [4.0, 5.0, 6.0])


@pytest.mark.parametrize(
    "column, expected_a, expected_b",
    [
        # open values as given below
        ("open", [10.0, 11.0], [20.0, 21.0]),
        # volume values as given below
        ("volume", [500.0, 600.0], [700.0, 800.0]),
    ],
)
def test_selected_column_is_used(column, expected_a, expected_b):
    data = {
        "A/USDT": _frame([1.0, 2.0], open_=[10.0, 11.0], volume=[500.0, 600.0]),
        "B/USDT": _frame([3.0, 4.0], open_=[20.0, 21.0], volume=[700.0, 800.0]),
    }
    result = combine_dataframes_by_column(data, column=column)

    assert set(result.columns) == {"A/USDT", "B/USDT"}
    assert len(result) == 2
    np.testing.assert_array_equal(result["A/USDT"].to_numpy(), expected_a)
    np.testing.assert_array_equal(result["B/USDT"].to_numpy(), expected_b)


def test_single_pair():
    result = combine_dataframes_by_column({"ETH/BTC": _frame([7.5, 8.5, 9.5])})

    assert list(result.columns) == ["ETH/BTC"]
    # close copied unchanged: 7.5, 8.5, 9.5
    np.testing.assert_array_equal(result["ETH/BTC"].to_numpy(), [7.5, 8.5, 9.5])


def test_many_pairs_keep_their_own_values():
    # pair i has close [10*i + 1, 10*i + 2]
    data = {f"P{i}/BTC": _frame([10 * i + 1, 10 * i + 2]) for i in range(5)}
    result = combine_dataframes_by_column(data)

    # 5 keys -> 5 columns
    assert len(result.columns) == 5
    assert set(result.columns) == set(data)
    for i in range(5):
        np.testing.assert_array_equal(
            result[f"P{i}/BTC"].to_numpy(), [10 * i + 1, 10 * i + 2]
        )


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combine_dataframes_by_column({})


# NOT SETTLED: pairs may cover different dates; should rows be aligned on a "date" column, the index or position, and should unmatched rows be kept as NaN or dropped?
