import numpy as np
import pandas as pd
import pytest

from freqtrade.data.converter.orderflow import trades_orderflow_to_imbalances


def _make_df():
    bid = np.array([30.0, 5.0, 12.0, 40.0])
    ask = np.array([4.0, 25.0, 12.0, 2.0])
    return pd.DataFrame(
        {
            "bid": bid,
            "ask": ask,
            # per price level: 30+4=34, 5+25=30, 12+12=24, 40+2=42
            "total_volume": bid + ask,
        },
        index=pd.Index([100.0, 100.5, 101.0, 101.5], name="price"),
    )


def test_returns_dataframe():
    result = trades_orderflow_to_imbalances(_make_df(), imbalance_ratio=3, imbalance_volume=10)

    # documented return type: dataframe
    assert isinstance(result, pd.DataFrame)


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_result_reports_each_side(side):
    result = trades_orderflow_to_imbalances(_make_df(), imbalance_ratio=3, imbalance_volume=10)

    # documented: "dataframe with bid and ask imbalance", so each side is identifiable
    assert any(side in str(column).lower() for column in result.columns)


# NOT SETTLED: the imbalance formula is not given; is each side's ratio taken at the same price level or diagonally between adjacent levels, which way round, and must it exceed or only reach imbalance_ratio?
# NOT SETTLED: the role of imbalance_volume and the output form are not given; which volume must meet the minimum (one side, the total or the difference), and are the results boolean flags or numeric values under which column names?
