import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.btanalysis.bt_fileutils import load_backtest_analysis_data


# The documentation does not give the on-disk layout. These tests take it from
# freqtrade's storage convention:
#   results file:       <stem>.json or <stem>.zip
#   analysis data:      <stem>_<name>.pkl (next to the .json, or inside the .zip)
#   latest result file: .last_result.json -> {"latest_backtest": "<results file>"}

NAMES = ["signals", "rejected", "exited"]
STEM = "backtest-result-2024-01-01_00-00-00"
OTHER_STEM = "backtest-result-2023-06-01_00-00-00"


def _payload(name, offset=0):
    base = {"signals": 10, "rejected": 20, "exited": 30}[name] + offset
    return {
        "StrategyA": {
            "BTC/USDT": pd.DataFrame(
                {"value": np.array([base, base + 1]), "tag": [name, name]}
            )
        }
    }


def _write_result(directory, stem, kind, offset=0):
    if kind == "json":
        result = directory / f"{stem}.json"
        result.write_text("{}")
        for name in NAMES:
            (directory / f"{stem}_{name}.pkl").write_bytes(
                pickle.dumps(_payload(name, offset))
            )
    else:
        result = directory / f"{stem}.zip"
        with zipfile.ZipFile(result, "w") as zf:
            zf.writestr(f"{stem}.json", "{}")
            for name in NAMES:
                zf.writestr(f"{stem}_{name}.pkl", pickle.dumps(_payload(name, offset)))
    return result


def _set_latest(directory, result):
    (directory / ".last_result.json").write_text(
        json.dumps({"latest_backtest": result.name})
    )


def _assert_data(actual, name, offset=0):
    expected = _payload(name, offset)
    assert set(actual) == {"StrategyA"}
    assert set(actual["StrategyA"]) == {"BTC/USDT"}
    pd.testing.assert_frame_equal(
        actual["StrategyA"]["BTC/USDT"], expected["StrategyA"]["BTC/USDT"]
    )


@pytest.mark.parametrize("kind", ["json", "zip"])
@pytest.mark.parametrize("name", NAMES)
def test_load_from_results_file(tmp_path, kind, name):
    result = _write_result(tmp_path, STEM, kind)
    # signals: [10, 10+1]; rejected: [20, 20+1]; exited: [30, 30+1]
    _assert_data(load_backtest_analysis_data(result, name), name)


@pytest.mark.parametrize("kind", ["json", "zip"])
def test_load_from_string_path(tmp_path, kind):
    result = _write_result(tmp_path, STEM, kind)
    # signals: [10, 10+1 = 11]
    _assert_data(load_backtest_analysis_data(str(result), "signals"), "signals")


@pytest.mark.parametrize("kind", ["json", "zip"])
def test_load_from_relative_path(tmp_path, monkeypatch, kind):
    result = _write_result(tmp_path, STEM, kind)
    monkeypatch.chdir(tmp_path)
    # exited: [30, 30+1 = 31]
    _assert_data(load_backtest_analysis_data(Path(result.name), "exited"), "exited")


@pytest.mark.parametrize("kind", ["json", "zip"])
@pytest.mark.parametrize("name", NAMES)
def test_load_latest_from_directory(tmp_path, kind, name):
    _write_result(tmp_path, OTHER_STEM, kind, offset=100)
    latest = _write_result(tmp_path, STEM, kind)
    _set_latest(tmp_path, latest)
    # offset 0 for the latest result: signals 10, rejected 20, exited 30 (each then +1)
    _assert_data(load_backtest_analysis_data(tmp_path, name), name)


@pytest.mark.parametrize("kind", ["json", "zip"])
@pytest.mark.parametrize("as_type", [str, Path])
def test_filename_overrides_latest_in_directory(tmp_path, kind, as_type):
    other = _write_result(tmp_path, OTHER_STEM, kind, offset=100)
    latest = _write_result(tmp_path, STEM, kind)
    _set_latest(tmp_path, latest)
    actual = load_backtest_analysis_data(tmp_path, "rejected", filename=as_type(other.name))
    # rejected 20 + offset 100 = [120, 121]
    _assert_data(actual, "rejected", offset=100)


# LOOKS WRONG: `file_or_directory` is annotated as `Path`, but the documentation says a string is also accepted; I would expect `Path | str`, as for `filename`.

# NOT SETTLED: the names of the pickle files and zip members and the way the main file in a directory is chosen are not stated (these tests assume `<stem>_<name>.pkl` and `.last_result.json`); what layout is guaranteed?
# NOT SETTLED: the result when the requested analysis data does not exist is not stated; should the function return None, return an empty object, or raise?
