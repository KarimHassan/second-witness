from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from freqtrade.freqai.prediction_models.PyTorchMLPRegressor import PyTorchMLPRegressor


N_FEATURES = 3
HIDDEN_DIM = 16
DROPOUT = 0.2


def make_regressor(tmp_path, dropout=DROPOUT, n_steps=8, learning_rate=3e-4):
    config = {
        "user_data_dir": Path(tmp_path),
        "timeframe": "5m",
        "stake_currency": "USDT",
        "exchange": {"name": "binance", "pair_whitelist": ["BTC/USDT"]},
        "freqai": {
            "enabled": True,
            "identifier": "unit-test",
            "train_period_days": 2,
            "backtest_period_days": 1,
            "continual_learning": False,
            "activate_tensorboard": False,
            "feature_parameters": {
                "include_timeframes": ["5m"],
                "include_corr_pairlist": [],
                "label_period_candles": 1,
            },
            "data_split_parameters": {"test_size": 0.2},
            "model_training_parameters": {
                "learning_rate": learning_rate,
                "trainer_kwargs": {"n_steps": n_steps, "batch_size": 64, "n_epochs": None},
                "model_kwargs": {
                    "hidden_dim": HIDDEN_DIM,
                    "dropout_percent": dropout,
                    "n_layer": 1,
                },
            },
        },
    }
    regressor = PyTorchMLPRegressor(config=config)
    regressor.tb_logger = MagicMock()
    return regressor


def make_data():
    rng = np.random.default_rng(0)
    data = {}
    for split, rows in (("train", 256), ("test", 64)):
        x = rng.uniform(-1.0, 1.0, size=(rows, N_FEATURES))
        y = 2.0 * x[:, 0] + 1.0
        data[f"{split}_features"] = pd.DataFrame(x, columns=["f0", "f1", "f2"])
        data[f"{split}_labels"] = pd.DataFrame({"&-target": y})
        data[f"{split}_weights"] = np.ones(rows)
    return data


def fit(regressor, data):
    return regressor.fit(data, SimpleNamespace(pair="BTC/USDT"))


def network_of(result):
    network = getattr(result, "model", result)
    assert isinstance(network, torch.nn.Module)
    return network


def predict(network, features):
    device = next(network.parameters()).device
    x = torch.tensor(features.to_numpy(), dtype=torch.float32, device=device)
    network.eval()
    with torch.no_grad():
        return network(x)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_fit_returns_object_holding_a_torch_model(tmp_path):
    result = fit(make_regressor(tmp_path), make_data())

    assert result is not None
    network_of(result)


def test_model_predicts_one_float_per_row(tmp_path):
    data = make_data()
    network = network_of(fit(make_regressor(tmp_path), data))

    output = predict(network, data["test_features"])

    # 64 test rows, 1 label column -> shape (64, 1)
    assert output.shape == (64, 1)
    assert output.dtype.is_floating_point
    assert torch.isfinite(output).all()


def test_model_input_width_matches_feature_count(tmp_path):
    network = network_of(fit(make_regressor(tmp_path), make_data()))

    linears = [m for m in network.modules() if isinstance(m, torch.nn.Linear)]

    # features f0, f1, f2 -> 3 inputs
    assert linears[0].in_features == 3


def test_model_kwargs_hidden_dim_is_applied(tmp_path):
    network = network_of(fit(make_regressor(tmp_path), make_data()))

    widths = [m.out_features for m in network.modules() if isinstance(m, torch.nn.Linear)]

    # configured hidden_dim = 16
    assert 16 in widths


def test_model_kwargs_dropout_percent_is_applied(tmp_path):
    network = network_of(fit(make_regressor(tmp_path), make_data()))

    rates = [m.p for m in network.modules() if isinstance(m, torch.nn.Dropout)]

    assert rates
    # configured dropout_percent = 0.2
    assert all(rate == pytest.approx(0.2) for rate in rates)


def test_fit_learns_a_linear_target(tmp_path):
    data = make_data()
    regressor = make_regressor(tmp_path, dropout=0.0, n_steps=600, learning_rate=1e-2)
    network = network_of(fit(regressor, data))

    output = predict(network, data["test_features"]).cpu().numpy().ravel()
    target = data["test_labels"]["&-target"].to_numpy()
    mse = np.mean((output - target) ** 2)

    # y = 2*x0 + 1 with x0 ~ U(-1, 1): var(y) = 4 * (2**2 / 12) = 4/3,
    # the error of the best constant prediction; a trained model must be far below it
    assert mse < 0.1 * (4.0 / 3.0)


def test_fit_does_not_modify_input_data(tmp_path):
    data = make_data()
    original = make_data()

    fit(make_regressor(tmp_path), data)

    for key in ("train_features", "train_labels", "test_features", "test_labels"):
        pd.testing.assert_frame_equal(data[key], original[key])


# NOT SETTLED: the return value of `fit` is typed only as `Any`; should it return the trainer (holding the model) or the bare torch model?
# NOT SETTLED: the example pairs `n_steps` with `n_epochs: null`; when both are set, which one controls the training length?
