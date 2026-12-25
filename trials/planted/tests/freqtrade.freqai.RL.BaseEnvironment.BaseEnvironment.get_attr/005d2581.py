import numpy as np
import pandas as pd
import pytest
from gymnasium import spaces

from freqtrade.freqai.RL.BaseEnvironment import BaseEnvironment


class _Env(BaseEnvironment):
    def set_action_space(self):
        self.action_space = spaces.Discrete(3)

    def step(self, action: int):
        return None

    def calculate_reward(self, action: int) -> float:
        return 0.0

    def is_tradesignal(self, action: int) -> bool:
        return False

    def _is_valid(self, action: int) -> bool:
        return True


@pytest.fixture
def env():
    n = 50
    df = pd.DataFrame({"f1": np.linspace(0.0, 1.0, n), "f2": np.linspace(1.0, 2.0, n)})
    prices = pd.DataFrame({
        "open": np.linspace(100.0, 110.0, n),
        "high": np.linspace(101.0, 111.0, n),
        "low": np.linspace(99.0, 109.0, n),
        "close": np.linspace(100.5, 110.5, n),
        "volume": np.full(n, 1000.0),
    })
    config = {
        "stake_amount": 100,
        "stake_currency": "USDT",
        "trading_mode": "spot",
        "margin_mode": "",
        "freqai": {
            "rl_config": {
                "max_trade_duration_candles": 100,
                "max_training_drawdown_pct": 0.8,
                "add_state_info": False,
                "model_reward_parameters": {"rr": 1, "profit_aim": 0.025},
                "randomize_starting_position": False,
                "drop_ohlc_from_features": False,
            },
        },
    }
    return _Env(
        df=df,
        prices=prices,
        df_raw=prices.copy(),
        reward_kwargs={"rr": 1, "profit_aim": 0.025},
        window_size=10,
        config=config,
        pair="BTC/USDT",
    )


@pytest.mark.parametrize(
    "value",
    [
        7,  # integer attribute comes back as 7
        -2.5,  # float attribute comes back as -2.5
        "abc",  # string attribute comes back as "abc"
        True,  # boolean attribute comes back as True
        None,  # an attribute holding None comes back as None
    ],
)
def test_get_attr_returns_scalar_value(env, value):
    env.custom_attribute = value
    result = env.get_attr("custom_attribute")
    assert type(result) is type(value)
    assert result == value


@pytest.mark.parametrize(
    "value",
    [
        [1, 2, 3],
        {"a": 1},
        np.array([1.0, 2.0]),
        pd.DataFrame({"x": [1, 2]}),
    ],
)
def test_get_attr_returns_the_attribute_object_itself(env, value):
    env.custom_attribute = value
    # the attribute itself is returned, so it is the very same object
    assert env.get_attr("custom_attribute") is value


def test_get_attr_selects_the_requested_attribute(env):
    env.first_attribute = 1
    env.second_attribute = 2
    assert env.get_attr("first_attribute") == 1  # first_attribute was set to 1
    assert env.get_attr("second_attribute") == 2  # second_attribute was set to 2


def test_get_attr_reflects_updated_value(env):
    env.custom_attribute = 10
    assert env.get_attr("custom_attribute") == 10  # initial value 10
    env.custom_attribute = 11
    assert env.get_attr("custom_attribute") == 11  # updated value 10 + 1 = 11


def test_get_attr_returns_attribute_set_by_set_action_space(env):
    result = env.get_attr("action_space")
    assert result is env.action_space
    assert result.n == 3  # the subclass above defines Discrete(3)


def test_get_attr_returns_method_of_environment(env):
    method = env.get_attr("calculate_reward")
    assert method(0) == 0.0  # the subclass above always returns 0.0
