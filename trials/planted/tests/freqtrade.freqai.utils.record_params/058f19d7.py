from pathlib import Path

import pytest

from freqtrade.freqai.utils import record_params


def make_config():
    return {
        "timeframe": "5m",
        "stake_currency": "USDT",
        "exchange": {"name": "binance", "pair_whitelist": ["SENTINELCOIN/USDT"]},
        "freqai": {
            "identifier": "sentinel_identifier",
            "train_period_days": 30,
            "backtest_period_days": 7,
            "feature_parameters": {
                "include_timeframes": ["5m", "1h"],
                "include_corr_pairlist": ["CORRCOIN/USDT"],
                "label_period_candles": 24,
            },
            "data_split_parameters": {"test_size": 0.25},
            "model_training_parameters": {"sentinel_model_parameter": 137},
        },
    }


def recorded_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file())


def test_returns_none(tmp_path):
    # The signature declares a return type of None
    assert record_params(make_config(), tmp_path) is None


def test_writes_a_record_in_full_path(tmp_path):
    record_params(make_config(), tmp_path)
    # "Records run params in the full path": the empty directory gains content
    assert len(recorded_bytes(tmp_path)) > 0


@pytest.mark.parametrize(
    "parameter_name",
    [
        b"sentinel_model_parameter",  # key from model_training_parameters
    ],
)
def test_record_contains_run_parameter(tmp_path, parameter_name):
    record_params(make_config(), tmp_path)
    # Reproducing a run needs its model training parameters in the record
    assert parameter_name in recorded_bytes(tmp_path)


def test_record_reflects_the_config_given(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()

    first = make_config()
    second = make_config()
    first["freqai"]["model_training_parameters"] = {"first_only_parameter": 1}
    second["freqai"]["model_training_parameters"] = {"second_only_parameter": 2}

    record_params(first, first_dir)
    record_params(second, second_dir)

    # Each record holds its own run's parameter and not the other run's
    assert b"first_only_parameter" in recorded_bytes(first_dir)
    assert b"second_only_parameter" not in recorded_bytes(first_dir)
    assert b"second_only_parameter" in recorded_bytes(second_dir)
    assert b"first_only_parameter" not in recorded_bytes(second_dir)


# NOT SETTLED: "run params" is not defined; which config sections must be recorded, and must secrets such as exchange API keys be left out?
# NOT SETTLED: the output is not described; what file name and format should be written inside full_path?
