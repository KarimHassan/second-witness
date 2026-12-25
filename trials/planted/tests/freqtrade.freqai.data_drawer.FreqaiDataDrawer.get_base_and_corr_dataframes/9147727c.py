import numpy as np
import pandas as pd
import pytest

from freqtrade.configuration import TimeRange
from freqtrade.freqai.data_drawer import FreqaiDataDrawer
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen


T0 = 1704067200  # 2024-01-01 00:00:00 UTC
PAIRS = ["AAA/USDT", "BTC/USDT", "ETH/USDT", "ZZZ/USDT"]
TIMEFRAMES = ["5m", "1h"]


def offset(pair, tf):
    # unique for every (pair, timeframe), so each frame can be recognised by its values
    return 1000 * PAIRS.index(pair) + 100 * TIMEFRAMES.index(tf)


def make_frame(pair, tf):
    close = np.arange(10, dtype=float) + offset(pair, tf)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC"),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.ones(10),
        }
    )


def run(tmp_path, pair="AAA/USDT", corr=("BTC/USDT", "ETH/USDT"), start_h=2.5, stop_h=6.5):
    config = {
        "user_data_dir": tmp_path,
        "freqai": {
            "identifier": "unit",
            "train_period_days": 2,
            "backtest_period_days": 1,
            "feature_parameters": {
                "include_timeframes": list(TIMEFRAMES),
                "include_corr_pairlist": list(corr),
            },
            "data_split_parameters": {},
            "model_training_parameters": {},
        },
    }
    drawer = FreqaiDataDrawer(tmp_path, config)
    drawer.historic_data = {p: {tf: make_frame(p, tf) for tf in TIMEFRAMES} for p in PAIRS}
    dk = FreqaiDataKitchen(config, live=True, pair=pair)
    timerange = TimeRange("date", "date", T0 + int(start_h * 3600), T0 + int(stop_h * 3600))
    return drawer.get_base_and_corr_dataframes(timerange, pair, dk)


def frames(obj):
    if isinstance(obj, pd.DataFrame):
        return [obj]
    assert isinstance(obj, dict)
    return [frame for value in obj.values() for frame in frames(value)]


def signature(frame):
    return tuple(float(v) for v in frame["close"])


def expected(pairs, rows):
    return {tuple(float(offset(p, tf) + i) for i in rows) for p in pairs for tf in TIMEFRAMES}


def signatures(obj):
    return {signature(f) for f in frames(obj)}


def test_returns_two_dictionaries(tmp_path):
    result = run(tmp_path)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all(isinstance(part, dict) for part in result)


def test_base_and_corr_are_separated(tmp_path):
    first, second = run(tmp_path)
    # candles are at hours 0..9; the range 2.5h..6.5h holds hours 3, 4, 5, 6
    base = expected(["AAA/USDT"], [3, 4, 5, 6])  # 1 pair * 2 timeframes
    corr = expected(["BTC/USDT", "ETH/USDT"], [3, 4, 5, 6])  # 2 pairs * 2 timeframes
    assert {frozenset(signatures(first)), frozenset(signatures(second))} == {
        frozenset(base),
        frozenset(corr),
    }


def test_unrelated_pair_is_not_returned(tmp_path):
    first, second = run(tmp_path)
    values = [v for f in frames(first) + frames(second) for v in f["close"]]
    assert values
    # ZZZ/USDT is index 3, so all of its values are >= 1000 * 3 = 3000
    assert max(values) < 3000


def test_other_present_pair_gets_its_own_data(tmp_path):
    first, second = run(tmp_path, pair="ZZZ/USDT", corr=["BTC/USDT"])
    # ZZZ: 3000+i and 3100+i; BTC: 1000+i and 1100+i; i = 3..6
    assert signatures(first) | signatures(second) == expected(
        ["ZZZ/USDT", "BTC/USDT"], [3, 4, 5, 6]
    )


def test_no_corr_pairs_returns_only_present_pair(tmp_path):
    first, second = run(tmp_path, corr=[])
    # AAA: 0+i and 100+i; i = 3..6
    assert signatures(first) | signatures(second) == expected(["AAA/USDT"], [3, 4, 5, 6])


def test_present_pair_in_corr_list_is_still_returned_with_others(tmp_path):
    first, second = run(tmp_path, corr=["AAA/USDT", "BTC/USDT"])
    # AAA: 0+i and 100+i; BTC: 1000+i and 1100+i; i = 3..6
    assert signatures(first) | signatures(second) == expected(
        ["AAA/USDT", "BTC/USDT"], [3, 4, 5, 6]
    )


@pytest.mark.parametrize(
    "start_h, stop_h, rows",
    [
        (0.5, 3.5, [1, 2, 3]),  # hours strictly between 0.5 and 3.5
        (5.5, 8.5, [6, 7, 8]),  # hours strictly between 5.5 and 8.5
    ],
)
def test_frames_follow_requested_timerange(tmp_path, start_h, stop_h, rows):
    first, second = run(tmp_path, start_h=start_h, stop_h=stop_h)
    assert signatures(first) | signatures(second) == expected(
        ["AAA/USDT", "BTC/USDT", "ETH/USDT"], rows
    )


# LOOKS WRONG: the docstring documents `:param metadata: dict` (strategy furnished pair metadata), I would expect `pair: str` (and an entry for `dk`), because the signature has no `metadata` argument.

# NOT SETTLED: the return annotation gives two dicts without saying which is which or how they are keyed; is the order (base, corr), as the method name suggests, or (corr, base), and what are the keys?
# NOT SETTLED: when the present pair is also in include_corr_pairlist, should its data be repeated among the correlated dataframes or only appear as base data?
